//! Raw Linux uinput via `/dev/uinput` (no evdev crate dependency).

use std::fs::OpenOptions;
use std::io::Write;
use std::os::fd::{AsRawFd, OwnedFd};
use std::os::unix::fs::OpenOptionsExt;
use std::thread;
use std::time::Duration;

use gesture_engine::{Action, ActionType, SystemAction, SystemActionType};
use libc::{c_char, c_int, c_void, ioctl};

use crate::{InputError, PointerBackend, SystemBackend};

const UI_SET_EVBIT: u64 = 0x40045564;
const UI_SET_KEYBIT: u64 = 0x40045565;
const UI_SET_RELBIT: u64 = 0x40045566;
const UI_SET_ABSBIT: u64 = 0x40045567;
const UI_SET_PROPBIT: u64 = 0x4004556e;
const UI_DEV_SETUP: u64 = 0x405c5503;
const UI_DEV_CREATE: u64 = 0x5501;
const UI_DEV_DESTROY: u64 = 0x5502;

const EV_SYN: u16 = 0x00;
const EV_KEY: u16 = 0x01;
const EV_REL: u16 = 0x02;
const EV_ABS: u16 = 0x03;
const SYN_REPORT: u16 = 0;
const ABS_X: u16 = 0x00;
const ABS_Y: u16 = 0x01;
const REL_X: u16 = 0x00;
const REL_Y: u16 = 0x01;
const REL_WHEEL: u16 = 0x08;
const REL_WHEEL_HI_RES: u16 = 0x0b;
const BTN_LEFT: u16 = 0x110;
const BTN_RIGHT: u16 = 0x111;
const BTN_MIDDLE: u16 = 0x112;
const INPUT_PROP_POINTER: u16 = 0x00;

/// How to drive the virtual pointer.
///
/// GNOME Wayland often ignores absolute `ABS_X`/`ABS_Y` uinput mice (they show up
/// as `js*` joysticks). Relative `REL_X`/`REL_Y` deltas behave like a normal mouse.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PointerMode {
    Absolute,
    Relative,
}

fn detect_pointer_mode() -> PointerMode {
    match std::env::var("GESTURE_POINTER")
        .unwrap_or_default()
        .to_ascii_lowercase()
        .as_str()
    {
        "abs" | "absolute" => PointerMode::Absolute,
        "rel" | "relative" => PointerMode::Relative,
        _ => {
            // auto: prefer relative on Wayland / GNOME Wayland sessions
            let wayland = std::env::var_os("WAYLAND_DISPLAY").is_some()
                || std::env::var("XDG_SESSION_TYPE")
                    .map(|t| t.eq_ignore_ascii_case("wayland"))
                    .unwrap_or(false);
            if wayland {
                PointerMode::Relative
            } else {
                PointerMode::Absolute
            }
        }
    }
}

const KEY_LEFTCTRL: u16 = 29;
const KEY_LEFTSHIFT: u16 = 42;
const KEY_LEFTMETA: u16 = 125;
const KEY_TAB: u16 = 15;
const KEY_W: u16 = 17;
const KEY_H: u16 = 35;
const KEY_PAGEUP: u16 = 104;
const KEY_PAGEDOWN: u16 = 109;

#[repr(C)]
struct InputId {
    bustype: u16,
    vendor: u16,
    product: u16,
    version: u16,
}

#[repr(C)]
struct UinputSetup {
    id: InputId,
    name: [c_char; 80],
    ff_effects_max: u32,
}

#[repr(C)]
struct InputAbsinfo {
    value: i32,
    minimum: i32,
    maximum: i32,
    fuzz: i32,
    flat: i32,
    resolution: i32,
}

#[repr(C)]
struct UinputAbsSetup {
    code: u16,
    _pad: u16,
    absinfo: InputAbsinfo,
}

const UI_ABS_SETUP: u64 = 0x401c5504;

#[repr(C)]
struct InputEvent {
    time: libc::timeval,
    type_: u16,
    code: u16,
    value: i32,
}

fn ioctl_set(fd: c_int, req: u64, arg: u64) -> Result<(), InputError> {
    let rc = unsafe { ioctl(fd, req, arg) };
    if rc < 0 {
        return Err(InputError::Unavailable(format!(
            "ioctl {req:#x} failed: {}",
            std::io::Error::last_os_error()
        )));
    }
    Ok(())
}

fn name_buf(name: &str) -> [c_char; 80] {
    let mut buf = [0 as c_char; 80];
    for (i, b) in name.bytes().take(79).enumerate() {
        buf[i] = b as c_char;
    }
    buf
}

fn write_event(fd: &OwnedFd, type_: u16, code: u16, value: i32) -> Result<(), InputError> {
    let ev = InputEvent {
        time: libc::timeval {
            tv_sec: 0,
            tv_usec: 0,
        },
        type_,
        code,
        value,
    };
    let bytes = unsafe {
        std::slice::from_raw_parts(
            &ev as *const _ as *const u8,
            std::mem::size_of::<InputEvent>(),
        )
    };
    // OwnedFd doesn't implement Write; use raw write
    let n = unsafe {
        libc::write(
            fd.as_raw_fd(),
            bytes.as_ptr() as *const c_void,
            bytes.len(),
        )
    };
    if n < 0 {
        return Err(InputError::Io(std::io::Error::last_os_error()));
    }
    Ok(())
}

fn syn(fd: &OwnedFd) -> Result<(), InputError> {
    write_event(fd, EV_SYN, SYN_REPORT, 0)
}

pub struct LinuxPointer {
    fd: OwnedFd,
    screen: (i32, i32),
    mode: PointerMode,
    /// Last absolute target (for relative deltas). `None` until the first move.
    last_pos: Option<(i32, i32)>,
    mouse_held: bool,
    scroll_accum: f64,
}

impl LinuxPointer {
    pub fn open(screen: (i32, i32)) -> Result<Self, InputError> {
        let mode = detect_pointer_mode();
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open("/dev/uinput")
            .map_err(|e| InputError::Unavailable(format!("open /dev/uinput: {e}")))?;
        let fd: OwnedFd = file.into();
        let raw = fd.as_raw_fd();

        ioctl_set(raw, UI_SET_EVBIT, EV_KEY as u64)?;
        ioctl_set(raw, UI_SET_EVBIT, EV_REL as u64)?;
        for code in [BTN_LEFT, BTN_RIGHT, BTN_MIDDLE] {
            ioctl_set(raw, UI_SET_KEYBIT, code as u64)?;
        }
        // Relative axes always — needed for Wayland and for scroll.
        ioctl_set(raw, UI_SET_RELBIT, REL_X as u64)?;
        ioctl_set(raw, UI_SET_RELBIT, REL_Y as u64)?;
        ioctl_set(raw, UI_SET_RELBIT, REL_WHEEL as u64)?;
        ioctl_set(raw, UI_SET_RELBIT, REL_WHEEL_HI_RES as u64)?;
        // Match a real USB mouse: do NOT set INPUT_PROP_POINTER. With ABS + high
        // resolution, udev previously advertised a ~19×10 mm "tablet" and GNOME
        // Wayland effectively ignored / clamped the pointer.

        if mode == PointerMode::Absolute {
            ioctl_set(raw, UI_SET_EVBIT, EV_ABS as u64)?;
            ioctl_set(raw, UI_SET_ABSBIT, ABS_X as u64)?;
            ioctl_set(raw, UI_SET_ABSBIT, ABS_Y as u64)?;
            ioctl_set(raw, UI_SET_PROPBIT, INPUT_PROP_POINTER as u64)?;
            let (w, h) = screen;
            // resolution = units per mm. Pick so udev WIDTH/HEIGHT_MM ≈ panel size
            // (≈340×190 mm for a 15" 1080p laptop), not the old resolution=100 toy pad.
            let res_x = ((w - 1).max(1) as f64 / 340.0).round().max(1.0) as i32;
            let res_y = ((h - 1).max(1) as f64 / 190.0).round().max(1.0) as i32;
            for (code, max, res) in [
                (ABS_X, (w - 1).max(1), res_x),
                (ABS_Y, (h - 1).max(1), res_y),
            ] {
                let setup = UinputAbsSetup {
                    code,
                    _pad: 0,
                    absinfo: InputAbsinfo {
                        value: 0,
                        minimum: 0,
                        maximum: max,
                        fuzz: 0,
                        flat: 0,
                        resolution: res,
                    },
                };
                let rc = unsafe { ioctl(raw, UI_ABS_SETUP, &setup as *const _ as *const c_void) };
                if rc < 0 {
                    return Err(InputError::Unavailable(format!(
                        "UI_ABS_SETUP: {}",
                        std::io::Error::last_os_error()
                    )));
                }
            }
        }

        let setup = UinputSetup {
            id: InputId {
                bustype: 0x03,
                vendor: 0x0001,
                product: 0x0001,
                version: 1,
            },
            name: name_buf("Gesture OS Control Mouse"),
            ff_effects_max: 0,
        };
        let rc = unsafe { ioctl(raw, UI_DEV_SETUP, &setup as *const _ as *const c_void) };
        if rc < 0 {
            return Err(InputError::Unavailable(format!(
                "UI_DEV_SETUP: {}",
                std::io::Error::last_os_error()
            )));
        }
        ioctl_set(raw, UI_DEV_CREATE, 0)?;
        thread::sleep(Duration::from_millis(100));

        eprintln!(
            "gesture-input: pointer mode={mode:?} screen={}x{} (override with GESTURE_POINTER=rel|abs)",
            screen.0, screen.1
        );

        Ok(Self {
            fd,
            screen,
            mode,
            last_pos: None,
            mouse_held: false,
            scroll_accum: 0.0,
        })
    }

    fn move_to(&mut self, x: i32, y: i32) -> Result<(), InputError> {
        let (w, h) = self.screen;
        match self.mode {
            PointerMode::Absolute => {
                let cx = x.clamp(0, w - 1);
                let cy = y.clamp(0, h - 1);
                write_event(&self.fd, EV_ABS, ABS_X, cx)?;
                write_event(&self.fd, EV_ABS, ABS_Y, cy)?;
                syn(&self.fd)?;
                self.last_pos = Some((cx, cy));
                Ok(())
            }
            PointerMode::Relative => {
                // Keep an unclamped logical position so ROI overshoot still produces
                // deltas when the OS cursor is stuck short of the screen edge.
                if let Some((lx, ly)) = self.last_pos {
                    let mut dx = x - lx;
                    let mut dy = y - ly;
                    // Soft edge nudge: if target is past the screen and last was already
                    // at/near the edge, keep a small push so relative drift can catch up.
                    if x >= w - 1 && lx >= w - 2 && dx <= 0 {
                        dx = 2;
                    } else if x <= 0 && lx <= 1 && dx >= 0 {
                        dx = -2;
                    }
                    if y >= h - 1 && ly >= h - 2 && dy <= 0 {
                        dy = 2;
                    } else if y <= 0 && ly <= 1 && dy >= 0 {
                        dy = -2;
                    }
                    // Cap per-frame jump to avoid teleports after tracking gaps.
                    dx = dx.clamp(-120, 120);
                    dy = dy.clamp(-120, 120);
                    if dx != 0 || dy != 0 {
                        write_event(&self.fd, EV_REL, REL_X, dx)?;
                        write_event(&self.fd, EV_REL, REL_Y, dy)?;
                        syn(&self.fd)?;
                    }
                }
                // First sample: adopt target without a huge warp (same as Python ydotool path).
                self.last_pos = Some((x, y));
                Ok(())
            }
        }
    }

    fn button(&mut self, code: u16, down: bool) -> Result<(), InputError> {
        write_event(&self.fd, EV_KEY, code, if down { 1 } else { 0 })?;
        syn(&self.fd)
    }

    fn click(&mut self, code: u16) -> Result<(), InputError> {
        self.button(code, true)?;
        thread::sleep(Duration::from_millis(20));
        self.button(code, false)
    }

    fn scroll(&mut self, lines: f64) -> Result<(), InputError> {
        self.scroll_accum += lines;
        let n = self.scroll_accum as i32;
        if n != 0 {
            write_event(&self.fd, EV_REL, REL_WHEEL, n)?;
            write_event(&self.fd, EV_REL, REL_WHEEL_HI_RES, n * 120)?;
            syn(&self.fd)?;
            self.scroll_accum -= n as f64;
        }
        Ok(())
    }
}

impl Drop for LinuxPointer {
    fn drop(&mut self) {
        let _ = ioctl_set(self.fd.as_raw_fd(), UI_DEV_DESTROY, 0);
    }
}

impl PointerBackend for LinuxPointer {
    fn execute_mouse(&mut self, actions: &[Action]) -> Result<(), InputError> {
        for a in actions {
            match a.type_ {
                ActionType::Move => {
                    self.move_to(a.x.unwrap_or(0), a.y.unwrap_or(0))?;
                }
                ActionType::Click => {
                    self.move_to(a.x.unwrap_or(0), a.y.unwrap_or(0))?;
                    self.click(BTN_LEFT)?;
                }
                ActionType::DoubleClick => {
                    self.move_to(a.x.unwrap_or(0), a.y.unwrap_or(0))?;
                    self.click(BTN_LEFT)?;
                    thread::sleep(Duration::from_millis(40));
                    self.click(BTN_LEFT)?;
                }
                ActionType::MouseDown => {
                    self.move_to(a.x.unwrap_or(0), a.y.unwrap_or(0))?;
                    self.button(BTN_LEFT, true)?;
                    self.mouse_held = true;
                }
                ActionType::MouseUp => {
                    self.button(BTN_LEFT, false)?;
                    self.mouse_held = false;
                }
                ActionType::RightClick => {
                    self.move_to(a.x.unwrap_or(0), a.y.unwrap_or(0))?;
                    self.click(BTN_RIGHT)?;
                }
                ActionType::MiddleClick => {
                    self.move_to(a.x.unwrap_or(0), a.y.unwrap_or(0))?;
                    self.click(BTN_MIDDLE)?;
                }
                ActionType::Scroll => {
                    self.scroll(a.amount)?;
                }
            }
        }
        Ok(())
    }

    fn release_all(&mut self) -> Result<(), InputError> {
        if self.mouse_held {
            self.button(BTN_LEFT, false)?;
            self.mouse_held = false;
        }
        Ok(())
    }
}

pub struct LinuxSystemRouter {
    fd: OwnedFd,
    volume_baseline: Option<i32>,
    super_held: bool,
}

impl LinuxSystemRouter {
    pub fn open() -> Result<Self, InputError> {
        let file = OpenOptions::new()
            .read(true)
            .write(true)
            .custom_flags(libc::O_NONBLOCK)
            .open("/dev/uinput")
            .map_err(|e| InputError::Unavailable(format!("open /dev/uinput: {e}")))?;
        let fd: OwnedFd = file.into();
        let raw = fd.as_raw_fd();
        ioctl_set(raw, UI_SET_EVBIT, EV_KEY as u64)?;
        for code in [
            KEY_LEFTMETA,
            KEY_TAB,
            KEY_LEFTSHIFT,
            KEY_LEFTCTRL,
            KEY_PAGEDOWN,
            KEY_PAGEUP,
            KEY_W,
            KEY_H,
        ] {
            ioctl_set(raw, UI_SET_KEYBIT, code as u64)?;
        }
        let setup = UinputSetup {
            id: InputId {
                bustype: 0x03,
                vendor: 0x0001,
                product: 0x0002,
                version: 1,
            },
            name: name_buf("Gesture OS Control Keys"),
            ff_effects_max: 0,
        };
        let rc = unsafe { ioctl(raw, UI_DEV_SETUP, &setup as *const _ as *const c_void) };
        if rc < 0 {
            return Err(InputError::Unavailable(format!(
                "UI_DEV_SETUP keys: {}",
                std::io::Error::last_os_error()
            )));
        }
        ioctl_set(raw, UI_DEV_CREATE, 0)?;
        thread::sleep(Duration::from_millis(100));
        Ok(Self {
            fd,
            volume_baseline: None,
            super_held: false,
        })
    }

    fn emit_combo(&self, codes: &[u16]) -> Result<(), InputError> {
        for &c in codes {
            write_event(&self.fd, EV_KEY, c, 1)?;
        }
        syn(&self.fd)?;
        thread::sleep(Duration::from_millis(30));
        for &c in codes.iter().rev() {
            write_event(&self.fd, EV_KEY, c, 0)?;
        }
        syn(&self.fd)
    }

    fn hold_super(&mut self, down: bool) -> Result<(), InputError> {
        if down == self.super_held {
            return Ok(());
        }
        write_event(&self.fd, EV_KEY, KEY_LEFTMETA, if down { 1 } else { 0 })?;
        syn(&self.fd)?;
        self.super_held = down;
        Ok(())
    }

    fn tap_tab(&self, reverse: bool) -> Result<(), InputError> {
        if reverse {
            write_event(&self.fd, EV_KEY, KEY_LEFTSHIFT, 1)?;
        }
        write_event(&self.fd, EV_KEY, KEY_TAB, 1)?;
        syn(&self.fd)?;
        thread::sleep(Duration::from_millis(30));
        write_event(&self.fd, EV_KEY, KEY_TAB, 0)?;
        if reverse {
            write_event(&self.fd, EV_KEY, KEY_LEFTSHIFT, 0)?;
        }
        syn(&self.fd)
    }

    fn set_volume_percent(&self, percent: i32) -> Result<(), InputError> {
        let percent = percent.clamp(0, 150);
        if which("wpctl") {
            let _ = std::process::Command::new("wpctl")
                .args([
                    "set-volume",
                    "@DEFAULT_AUDIO_SINK@",
                    &format!("{:.2}", percent as f64 / 100.0),
                ])
                .status();
        } else if which("pactl") {
            let _ = std::process::Command::new("pactl")
                .args([
                    "set-sink-volume",
                    "@DEFAULT_SINK@",
                    &format!("{percent}%"),
                ])
                .status();
        }
        Ok(())
    }

    fn current_volume_percent(&self) -> Option<i32> {
        if which("wpctl") {
            let out = std::process::Command::new("wpctl")
                .args(["get-volume", "@DEFAULT_AUDIO_SINK@"])
                .output()
                .ok()?;
            let s = String::from_utf8_lossy(&out.stdout);
            for token in s.replace("[MUTED]", " ").split_whitespace() {
                if let Ok(v) = token.parse::<f64>() {
                    if (0.0..=2.5).contains(&v) {
                        return Some((v * 100.0).round() as i32);
                    }
                }
            }
        }
        None
    }
}

fn which(bin: &str) -> bool {
    std::process::Command::new("which")
        .arg(bin)
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .status()
        .map(|s| s.success())
        .unwrap_or(false)
}

impl Drop for LinuxSystemRouter {
    fn drop(&mut self) {
        let _ = self.hold_super(false);
        let _ = ioctl_set(self.fd.as_raw_fd(), UI_DEV_DESTROY, 0);
    }
}

impl SystemBackend for LinuxSystemRouter {
    fn execute_system(&mut self, actions: &[SystemAction]) -> Result<(), InputError> {
        for action in actions {
            match action.type_ {
                SystemActionType::ToggleLauncher => {
                    self.emit_combo(&[KEY_LEFTMETA])?;
                }
                SystemActionType::AppSwitchHold => {
                    let was = self.super_held;
                    self.hold_super(true)?;
                    if !was {
                        thread::sleep(Duration::from_millis(220));
                    }
                }
                SystemActionType::AppSwitch => {
                    let was = self.super_held;
                    self.hold_super(true)?;
                    if !was {
                        thread::sleep(Duration::from_millis(220));
                    }
                    self.tap_tab(false)?;
                }
                SystemActionType::AppSwitchPrev => {
                    let was = self.super_held;
                    self.hold_super(true)?;
                    if !was {
                        thread::sleep(Duration::from_millis(220));
                    }
                    self.tap_tab(true)?;
                }
                SystemActionType::AppSwitchEnd => {
                    self.hold_super(false)?;
                }
                SystemActionType::WorkspaceSwitch => {
                    self.emit_combo(&[KEY_LEFTCTRL, KEY_TAB])?;
                }
                SystemActionType::TabPrev => {
                    self.emit_combo(&[KEY_LEFTCTRL, KEY_LEFTSHIFT, KEY_TAB])?;
                }
                SystemActionType::GnomeWorkspaceNext => {
                    self.emit_combo(&[KEY_LEFTMETA, KEY_PAGEDOWN])?;
                }
                SystemActionType::GnomeWorkspacePrev => {
                    self.emit_combo(&[KEY_LEFTMETA, KEY_PAGEUP])?;
                }
                SystemActionType::CloseTab => {
                    self.emit_combo(&[KEY_LEFTCTRL, KEY_W])?;
                }
                SystemActionType::MinimizeWindow => {
                    self.emit_combo(&[KEY_LEFTMETA, KEY_H])?;
                }
                SystemActionType::SetVolume => {
                    if let Some(v) = action.value {
                        if self.volume_baseline.is_none() {
                            self.volume_baseline = self.current_volume_percent();
                        }
                        self.set_volume_percent(v as i32)?;
                    }
                }
                SystemActionType::RollbackVolume => {
                    if let Some(b) = self.volume_baseline {
                        self.set_volume_percent(b)?;
                    }
                }
                _ => {}
            }
        }
        Ok(())
    }

    fn release_held(&mut self) -> Result<(), InputError> {
        self.hold_super(false)
    }

    fn adopt_volume_baseline(&mut self, baseline: Option<i32>) {
        if baseline.is_some() {
            self.volume_baseline = baseline;
        }
    }

    fn volume_baseline(&self) -> Option<i32> {
        self.volume_baseline
    }
}

/// Convenience: open both devices when `/dev/uinput` is usable.
pub struct UInputBundle {
    pub pointer: LinuxPointer,
    pub keys: LinuxSystemRouter,
}

impl UInputBundle {
    pub fn open(screen: (i32, i32)) -> Result<Self, InputError> {
        Ok(Self {
            pointer: LinuxPointer::open(screen)?,
            keys: LinuxSystemRouter::open()?,
        })
    }
}

// silence unused Write import on some toolchains
#[allow(dead_code)]
fn _touch_write(w: &mut dyn Write) {
    let _ = w;
}
