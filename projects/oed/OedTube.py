"""Open cylindrical side wall for the oedometric specimen."""

import equinox as eqx
import hydraxmpm as hdx
from hydraxmpm.forces.sdf_collider import apply_frictional_contact
from hydraxmpm.utils.math_helpers import safe_norm


class OedTubeSDF(hdx.SDFObjectBase):
    """Zero level set is a vertical tube; positive distance is inside."""

    radius: float

    def __init__(self, radius: float):
        self.radius = radius

    def signed_distance_local(self, state, pos_local):
        return self.radius - safe_norm(pos_local[:2])


class OedTubeCollider(hdx.SDFCollider):
    """Apply wall contact to grid nodes near the tube, without moving its particle boundary."""

    grid_contact_band: float = eqx.field(static=True)

    def __init__(self, *, sdf_idx: int, grid_contact_band: float):
        super().__init__(sdf_idx=sdf_idx, gap=0., friction=0.)
        self.grid_contact_band = grid_contact_band

    def _collide_node(self, dist, v_node, normal, v_object, friction, dt):
        return apply_frictional_contact(
            v_node, dist, normal, v_object, friction, dt,
            self.grid_contact_band, bias_factor=0.0,
        )
