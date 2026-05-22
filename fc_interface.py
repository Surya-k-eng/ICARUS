"""
fc_interface.py
═══════════════
Flight controller command interface — Pixhawk via MAVLink.

THIS FILE IS THE ONLY FILE THAT TALKS TO THE PIXHAWK.
Every other module imports from here. Nobody else knows about
MAVLink, serial ports, baud rates, or dronekit.

Nav team fills in the function bodies below.
All other files stay untouched.

Install
-------
    pip install dronekit pymavlink

Connect
-------
    USB  : /dev/ttyUSB0   baud 57600
    UART : /dev/ttyAMA0   baud 57600
    SITL : tcp:127.0.0.1:5760  (for software-in-the-loop testing)

Standalone terminal use (test without pipeline)
-----------------------------------------------
    python3
    >>> from fc_interface import connect, send_velocity, hover
    >>> connect()
    >>> send_velocity(0.1, 0.0, 0.0)   # nudge forward
    >>> hover()                         # stop
    >>> disconnect()

All functions print what they would do so the pipeline works
end-to-end even before the nav team fills in real commands.
"""

import logging
import time

log = logging.getLogger("fc_interface")

# ── Connection state ──────────────────────────────────────────────────────────
# Nav team: replace None with your vehicle object after connect()
# e.g. from dronekit import connect as dk_connect
#      _vehicle = dk_connect('/dev/ttyUSB0', baud=57600, wait_ready=True)

_vehicle = None


# ─────────────────────────────────────────────────────────────────────────────
# Connection
# ─────────────────────────────────────────────────────────────────────────────

def connect(port: str = '/dev/ttyUSB0', baud: int = 57600) -> bool:
    """
    Open connection to Pixhawk.
    Call once at startup before any other fc_interface function.

    Parameters
    ----------
    port : serial port or connection string
           USB  → '/dev/ttyUSB0'
           UART → '/dev/ttyAMA0'
           SITL → 'tcp:127.0.0.1:5760'
    baud : baud rate (default 57600)

    Returns
    -------
    True if connected, False if failed
    """
    global _vehicle
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # from dronekit import connect as dk_connect
    # try:
    #     _vehicle = dk_connect(port, baud=baud, wait_ready=True)
    #     log.info(f"Connected to Pixhawk on {port}")
    #     return True
    # except Exception as e:
    #     log.error(f"FC connect failed: {e}")
    #     return False
    # ─────────────────────────────────────────────────────────────────────────
    print(f"[FC STUB] connect({port}, baud={baud})")
    return True


def disconnect():
    """Close connection to Pixhawk. Call at shutdown."""
    global _vehicle
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # if _vehicle:
    #     _vehicle.close()
    #     _vehicle = None
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] disconnect()")


def is_connected() -> bool:
    """Returns True if vehicle connection is live."""
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # return _vehicle is not None and _vehicle.is_armable
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] is_connected() → True")
    return True


# ─────────────────────────────────────────────────────────────────────────────
# Arming and mode
# ─────────────────────────────────────────────────────────────────────────────

def arm() -> bool:
    """
    Arm the drone. Must be in GUIDED mode first.
    Returns True if armed successfully.
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # _vehicle.armed = True
    # timeout = time.time() + 10
    # while not _vehicle.armed and time.time() < timeout:
    #     time.sleep(0.5)
    # return _vehicle.armed
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] arm()")
    return True


def disarm():
    """Disarm the drone. Only call when landed."""
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # _vehicle.armed = False
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] disarm()")


def set_mode(mode: str):
    """
    Set flight mode.

    Common modes
    ------------
    'GUIDED'  — accept velocity/position commands from companion computer
    'LOITER'  — hold position using GPS (not available — no GPS in this challenge)
    'ALT_HOLD'— hold altitude, accept roll/pitch from RC
    'LAND'    — autonomous landing at current position
    'RTL'     — return to launch position
    'STABILIZE'— manual stabilised flight
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # from dronekit import VehicleMode
    # _vehicle.mode = VehicleMode(mode)
    # ─────────────────────────────────────────────────────────────────────────
    print(f"[FC STUB] set_mode({mode})")


# ─────────────────────────────────────────────────────────────────────────────
# Takeoff and landing
# ─────────────────────────────────────────────────────────────────────────────

def takeoff(altitude_m: float = 2.0):
    """
    Autonomous takeoff to target altitude in metres.
    Blocks until altitude reached or timeout.

    Parameters
    ----------
    altitude_m : target altitude above home in metres (default 2.0)
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # _vehicle.simple_takeoff(altitude_m)
    # while True:
    #     if _vehicle.location.global_relative_frame.alt >= altitude_m * 0.95:
    #         break
    #     time.sleep(0.5)
    # ─────────────────────────────────────────────────────────────────────────
    print(f"[FC STUB] takeoff({altitude_m}m)")


def land():
    """
    Land at current position.
    Sets mode to LAND — Pixhawk handles the descent.
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # set_mode('LAND')
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] land()")


def rtl():
    """
    Return to launch — fly back to home position and land.
    Used when all seeds acquired or battery low.
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # set_mode('RTL')
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] rtl()")


# ─────────────────────────────────────────────────────────────────────────────
# Core movement — these are called every frame by pipeline.py
# ─────────────────────────────────────────────────────────────────────────────

def send_velocity(vx: float, vy: float, vz: float,
                  duration_s: float = 0.1):
    """
    Send velocity command to Pixhawk in body NED frame.

    This is the primary movement command — called every frame
    by pipeline.py with values computed from centre_err.

    Parameters
    ----------
    vx         : forward velocity m/s  (+ = forward, - = backward)
    vy         : lateral velocity m/s  (+ = right,   - = left)
    vz         : vertical velocity m/s (+ = down,    - = up)
                 pass 0.0 to hold altitude
    duration_s : how long to apply (default 0.1s = one frame at 10fps)

    Nav team note
    -------------
    Use MAV_FRAME_BODY_NED with SET_POSITION_TARGET_LOCAL_NED.
    Type mask 0b0000111111000111 selects velocity only.

    Example dronekit implementation:
        from dronekit import mavutil
        msg = _vehicle.message_factory.set_position_target_local_ned_encode(
            0, 0, 0,
            mavutil.mavlink.MAV_FRAME_BODY_NED,
            0b0000111111000111,
            0, 0, 0,        # position — ignored
            vx, vy, vz,     # velocity
            0, 0, 0,        # acceleration — ignored
            0, 0            # yaw — ignored
        )
        _vehicle.send_mavlink(msg)
        _vehicle.flush()
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # from dronekit import mavutil
    # msg = _vehicle.message_factory.set_position_target_local_ned_encode(
    #     0, 0, 0,
    #     mavutil.mavlink.MAV_FRAME_BODY_NED,
    #     0b0000111111000111,
    #     0, 0, 0,
    #     vx, vy, vz,
    #     0, 0, 0,
    #     0, 0
    # )
    # _vehicle.send_mavlink(msg)
    # _vehicle.flush()
    # ─────────────────────────────────────────────────────────────────────────
    print(f"[FC STUB] send_velocity(vx={vx:+.3f}, vy={vy:+.3f}, vz={vz:+.3f})")


def hover():
    """
    Stop all movement — hold current position.
    Sends zero velocity. Pixhawk holds altitude on baro/IMU.
    """
    send_velocity(0.0, 0.0, 0.0)


def forward(speed_ms: float = 0.2):
    """Move forward at speed_ms m/s. Lateral and vertical hold."""
    send_velocity(speed_ms, 0.0, 0.0)


def backward(speed_ms: float = 0.2):
    """Move backward at speed_ms m/s."""
    send_velocity(-speed_ms, 0.0, 0.0)


def right(speed_ms: float = 0.2):
    """Move right at speed_ms m/s."""
    send_velocity(0.0, speed_ms, 0.0)


def left(speed_ms: float = 0.2):
    """Move left at speed_ms m/s."""
    send_velocity(0.0, -speed_ms, 0.0)


def up(speed_ms: float = 0.2):
    """Climb at speed_ms m/s."""
    send_velocity(0.0, 0.0, -speed_ms)   # NED: negative vz = up


def down(speed_ms: float = 0.2):
    """Descend at speed_ms m/s."""
    send_velocity(0.0, 0.0, speed_ms)    # NED: positive vz = down


def yaw(rate_deg_s: float = 20.0, clockwise: bool = True):
    """
    Rotate in place at rate_deg_s degrees per second.

    Parameters
    ----------
    rate_deg_s : rotation speed degrees per second
    clockwise  : True = clockwise, False = anticlockwise
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # direction = 1 if clockwise else -1
    # msg = _vehicle.message_factory.command_long_encode(
    #     0, 0,
    #     mavutil.mavlink.MAV_CMD_CONDITION_YAW,
    #     0,
    #     rate_deg_s,   # param1: target angle or rate
    #     rate_deg_s,   # param2: angular speed deg/s
    #     direction,    # param3: direction -1=CCW 1=CW
    #     1,            # param4: 1=relative
    #     0, 0, 0
    # )
    # _vehicle.send_mavlink(msg)
    # ─────────────────────────────────────────────────────────────────────────
    direction = "CW" if clockwise else "CCW"
    print(f"[FC STUB] yaw({rate_deg_s} deg/s {direction})")


# ─────────────────────────────────────────────────────────────────────────────
# Telemetry reads — nav team fills these in
# ─────────────────────────────────────────────────────────────────────────────

def get_altitude() -> float:
    """
    Current altitude in metres above home position.
    Used by pipeline.py to scale pixel-to-metre conversions.
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # return _vehicle.location.global_relative_frame.alt
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] get_altitude() → 2.0")
    return 2.0


def get_battery() -> dict:
    """
    Battery state.
    Returns {'voltage': float, 'current': float, 'level': int (0-100)}
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # return {
    #     'voltage': _vehicle.battery.voltage,
    #     'current': _vehicle.battery.current,
    #     'level'  : _vehicle.battery.level,
    # }
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] get_battery() → mock")
    return {'voltage': 12.4, 'current': 8.2, 'level': 80}


def get_heading() -> float:
    """Current heading in degrees 0-360. 0=North."""
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # return _vehicle.heading
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] get_heading() → 0.0")
    return 0.0


def is_armed() -> bool:
    """Returns True if motors are armed."""
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # return _vehicle.armed
    # ─────────────────────────────────────────────────────────────────────────
    print("[FC STUB] is_armed() → False")
    return False


# ─────────────────────────────────────────────────────────────────────────────
# Safety
# ─────────────────────────────────────────────────────────────────────────────

def emergency_stop():
    """
    Immediate safe stop — hover then land.
    Called by pipeline.py on any critical error.
    """
    print("[FC STUB] emergency_stop() — hover + land")
    hover()
    land()


def set_failsafe(action: str = 'RTL'):
    """
    Configure what happens on RC signal loss.

    Parameters
    ----------
    action : 'RTL' | 'LAND' | 'HOVER'
    """
    # ── NAV TEAM: fill this in ────────────────────────────────────────────────
    # param mapping depends on FC firmware version
    # ─────────────────────────────────────────────────────────────────────────
    print(f"[FC STUB] set_failsafe({action})")


# ─────────────────────────────────────────────────────────────────────────────
# CLI — test from terminal without pipeline
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == '__main__':
    import argparse

    parser = argparse.ArgumentParser(
        description="fc_interface — test FC commands from terminal"
    )
    parser.add_argument('--port', default='/dev/ttyUSB0')
    parser.add_argument('--baud', type=int, default=57600)
    parser.add_argument('--cmd',
                        choices=['hover', 'forward', 'backward',
                                 'left', 'right', 'up', 'down',
                                 'land', 'rtl', 'arm', 'disarm'],
                        default='hover')
    parser.add_argument('--speed', type=float, default=0.2)
    args = parser.parse_args()

    logging.basicConfig(level=logging.DEBUG)

    connect(args.port, args.baud)

    cmd_map = {
        'hover'   : hover,
        'forward' : lambda: forward(args.speed),
        'backward': lambda: backward(args.speed),
        'left'    : lambda: left(args.speed),
        'right'   : lambda: right(args.speed),
        'up'      : lambda: up(args.speed),
        'down'    : lambda: down(args.speed),
        'land'    : land,
        'rtl'     : rtl,
        'arm'     : arm,
        'disarm'  : disarm,
    }

    print(f"Executing: {args.cmd}")
    cmd_map[args.cmd]()
    disconnect()
