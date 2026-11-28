"""One 3D view, two eye views per selected device, and a shared native timeline."""
import rerun as rr
import rerun.blueprint as b

from .timeline import TIMELINE


def build_blueprint(config, *, replay=False, center=None, distance=1.0):
    rows = []
    for device in config.devices:
        rows.append(b.Horizontal(*[
            b.Spatial2DView(
                origin=f"/images/{device.serial}/{eye}",
                name=f"{device.name} | {device.serial} | {label}",
            )
            for eye, label in (("left", "Left"), ("right", "Right"))
        ]))
    target = center if center is not None else ([0, 0, .25] if config.aprilgrid.enabled else [0, .65, 0])
    if config.preset.enabled and center is None:
        target = [0, .15, -.16]
    position = ([target[i] + (1.2, -1.8, 1.2)[i]*distance for i in range(3)] if replay else
                [1.2, -1.8, 1.2] if config.aprilgrid.enabled or config.preset.enabled else [4, -6, 5])
    return b.Blueprint(
        b.Horizontal(
            b.Spatial3DView(
                origin="/world", name=("3D | Replay (m)" if replay else
                                        "3D | Preset starts (m)" if config.preset.enabled else
                                        "3D | Shared environment board (m)" if config.aprilgrid.enabled and config.aprilgrid.mode == "environment_board" else
                                        "3D | Head + AprilGrid hand starts (m)" if config.aprilgrid.enabled
                                        else "3D | Independent Frames / Display Offsets (m)"),
                contents=["/world/**"],
                # Configure Z-up in the blueprint, without a ViewCoordinates:xyz data stream.
                line_grid=b.LineGrid3D(visible=True, plane=rr.components.Plane3D.XY),
                eye_controls=b.EyeControls3D(
                    position=position,
                    look_target=target,
                    eye_up=[0, 0, 1]),
            ),
            b.Vertical(*rows),
            column_shares=[55, 45],
        ),
        b.TimePanel(expanded=True, timeline=TIMELINE,
                    play_state="paused" if replay else "following", playback_speed=1.0,
                    loop_mode="off" if replay else None),
        b.BlueprintPanel(state="collapsed"), b.SelectionPanel(state="collapsed"),
        auto_layout=False, auto_views=False,
    )
