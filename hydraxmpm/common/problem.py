import equinox as eqx
from functools import partial
import jax.numpy as jnp
import jax


class ProblemParams(eqx.Module):
    sim_id: int = 0


class ProblemSetup(eqx.Module):
    origin: tuple[float, float] | tuple[float, float, float]

    end: tuple[float, float] | tuple[float, float, float]

    cell_size: float = eqx.field(static=True)

    total_ppc: int = eqx.field(static=True)

    dt: float = eqx.field(static=True)

    total_time: float = eqx.field(static=True)

    output_time: float = eqx.field(static=True)

    def build_template(self, sim_params: ProblemParams):
        raise NotImplementedError

    @partial(jax.jit, static_argnames=["self", "callback"])
    def run(self, solver, state, callback=None):

        steps = int(self.total_time / self.dt)
        output_step = int(self.output_time / self.dt)

        def loop_body(i, val_state):

            next_state = solver(val_state)

            jax.lax.cond(
                i % output_step == 0,
                lambda s: jax.debug.callback(callback, solver, s),
                lambda s: None,
                next_state,
            )
            return next_state

        final_state = jax.lax.fori_loop(0, steps, loop_body, state)

        return final_state

    @partial(jax.jit, static_argnames=["self", "callback"])
    def run_strided(self, solver, state, callback=None):

        # Calculate steps and stride
        num_steps = int(self.total_time / self.dt)
        stride = int(self.output_time / self.dt)

        # Ensure we have at least one snapshot
        num_snapshots = num_steps // stride

        all_indices = jnp.arange(num_snapshots * stride).reshape(
            (num_snapshots, stride)
        )

        def outer_step(carry_state, indices_chunk):

            def inner_step(inner_carry, step_idx):
                next_state = solver(inner_carry)
                return next_state, None

            final_inner_state, history = jax.lax.scan(
                inner_step, carry_state, indices_chunk
            )

            if callback is not None:
                jax.debug.callback(callback, solver, final_inner_state, history)

            return final_inner_state, None

        # Run the outer loop
        final_state, history = jax.lax.scan(outer_step, state, all_indices)

        return final_state, None

    @partial(jax.jit, static_argnames=["self", "num_steps", "callback"])
    def run_steps(self, solver, state, num_steps, callback=None):
        """Run a fixed number of solver steps, with an optional callback each step."""

        def step(carry_state, _):
            next_state = solver(carry_state)

            if callback is not None:
                jax.debug.callback(callback, solver, next_state, None)

            return next_state, None

        final_state, history = jax.lax.scan(
            step,
            state,
            xs=None,
            length=num_steps,
        )

        return final_state, history
