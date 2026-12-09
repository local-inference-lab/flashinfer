"""The P8 serving tile and resident-grid policy.

These are the values the GLM-5.3 Flash serving image launches with. They are
one candidate of the launch configuration a plan races
(:class:`b12x.moe._shared.p8.launch.P8LaunchConfig`): a plan may pin another
tile or another resident-grid cap, and the race decides. Nothing here is a
fixed choice of the runtime. ``resolve_grid_cap`` is where the cap's owners
meet: an explicit constructor pin wins, then the raced configuration, then
this policy.
"""


def select_tile(expected_m):
    """The serving tile M of a launch of ``expected_m`` rows."""

    if type(expected_m) is not int or expected_m < 1:
        raise ValueError("expected_m must be a positive integer")
    return (16 if expected_m <= 1 else 32 if expected_m <= 256 else 64, 128)


def direct_grid_capacity(m: int, default: int = 64) -> int:
    """The serving resident-grid cap of a direct or grouped launch of ``m`` rows."""

    if m > 16:
        return 128
    return 188 if m >= 1 else default


def resolve_grid_cap(
    m: int,
    *,
    arm: int,
    config: int = 0,
    policy: bool = True,
    pin: int | None = None,
    max_clusters: int | None = None,
) -> int:
    """The resident-grid cap one launch uses.

    An explicit constructor pin wins over everything, so a raced cap can never
    change it. Otherwise a nonzero cap from the launch configuration (``config``,
    the race's winner) wins, and ``mac=0`` falls back to the runtime's grid
    policy (``policy``) or, with the policy off, to the arm's own cap (``arm``).
    When ``max_clusters`` is given, the resolved cap is clamped to the active
    device or green-context SM limit so cooperative launches stay resident.
    """

    if pin is not None:
        cap = int(pin)
    elif config:
        cap = int(config)
    elif policy:
        cap = direct_grid_capacity(int(m), int(arm))
    else:
        cap = int(arm)
    if max_clusters is not None:
        if (
            isinstance(max_clusters, bool)
            or not isinstance(max_clusters, int)
            or max_clusters < 1
        ):
            raise ValueError(f"max_clusters must be positive, got {max_clusters!r}")
        cap = min(cap, max_clusters)
    return cap
