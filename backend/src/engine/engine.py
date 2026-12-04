import jax
import jax.numpy as jnp
import numpy as np
import logging
from typing import Dict, Any, Tuple

from src.core.state import (
    create_world_state,
    activate_agents_multispecies,
    WorldState,
)
from src.core.species import build_species_arrays, build_prey_matrix
from src.core.types import DTYPE_COMPUTE
from src.systems.brain.policy import AgentBrain
from src.systems.brain.ncp import build_ncp_wiring
from src.systems.sensors import compute_obs_dim
# We need to import the step function. Ideally it should be here or imported.
# For now, I'll copy the simulation_step logic or import it if I move it to a separate file.
# The original main.py had simulation_step defined there. I should probably move it to 
# src.systems.simulation.py or keep it in engine.py as a static method or standalone function.
# Let's import it from where it was or move it.
# Since I am REFACTORING, I should probably CREATE a new file for the step logic to keep engine clean,
# OR put it in engine.py. 
# To avoid circular imports if I move it to a module that engine imports, let's keep it here 
# or in a `simulation_loop.py`. 
# Actually, `main.py` had `simulation_step`. I will move `simulation_step` and `create_brain` 
# to this file or a helper.
# Let's put `simulation_step` in `src/systems/loop.py` to keep it modular, 
# but for now, to reduce file hopping, I'll put it in `engine.py` as a private method or static function.

# Re-implementing imports from main.py
from src.systems.physics import apply_forces
from src.systems.sensors import build_all_observations
from src.systems.metabolism import update_metabolism
from src.systems.environment import (
    initialize_environment,
    advance_season,
    grow_vegetation,
    consume_vegetation,
    update_scent_map,
    compute_total_food_grid,
)
from src.systems.predation import resolve_predation_batch
from src.infrastructure.rocm_check import check_backend

logger = logging.getLogger("fauna.engine")

class SimulationEngine:
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.max_agents = config.get("max_agents", 500)
        self.grid_size = config.get("grid_size", 128)
        self.dt = config.get("dt", 0.1)
        self.biome_id = config.get("biome_id", 1)
        self.seed = config.get("seed", 42)
        
        self.check_backend()
        self._init_simulation()

    def check_backend(self):
        backend = check_backend()
        logger.info(f"JAX Backend: {backend}")

    def _init_simulation(self):
        logger.info("Initializing SimulationEngine...")
        
        # 1. Setup Brain & Observations
        self.num_neighbors = 5
        self.obs_dim = compute_obs_dim(self.num_neighbors)
        self.action_dim = 6
        
        # Initialize Brain
        self.brain, self.brain_params = self._create_brain(self.obs_dim, self.action_dim)
        
        # 2. Initialize World State
        self.world = create_world_state(
            max_agents=self.max_agents,
            hidden_dim=24,
            grid_size=(self.grid_size, self.grid_size),
            rng_seed=self.seed,
            biome_id=self.biome_id
        )
        
        # Initialize Environment
        env_data = initialize_environment(
            grid_size=(self.grid_size, self.grid_size),
            rng_seed=self.seed
        )
        self.world = self.world._replace(
            env=self.world.env._replace(
                biomass_c4=env_data["biomass_c4"],
                biomass_c3=env_data["biomass_c3"],
                cover_density=env_data["cover_density"],
                water_mask=env_data["water_mask"],
            )
        )
        
        # 3. Fauna & Species
        self.sp_arrays = build_species_arrays(self.biome_id, self.max_agents)
        self.prey_matrix = build_prey_matrix(self.biome_id)
        
        # Activate Agents
        self.world = activate_agents_multispecies(
            self.world, self.sp_arrays, world_bounds=100.0, rng=self.world.rng
        )
        
        # 4. Hidden States
        self.h_inter = jnp.zeros((self.max_agents, 24), dtype=DTYPE_COMPUTE)
        self.h_command = jnp.zeros((self.max_agents, 8), dtype=DTYPE_COMPUTE)
        
        # Jit the step function
        from functools import partial
        # num_neighbors (index 7) must be static for jax.lax.top_k
        self._step_fn = jax.jit(partial(simulation_step_logic, self.brain.apply), static_argnums=(7,))
        
        logger.info("SimulationEngine initialized.")

    def reset(self, config: Dict[str, Any] = None):
        if config:
            self.config.update(config)
            # Update specific params if needed
        self._init_simulation()

    def step(self):
        """Advances one simulation step."""
        self.world, self.h_inter, self.h_command, self.metrics = self._step_fn(
            self.world, self.brain_params, self.h_inter, self.h_command,
            self.sp_arrays, self.prey_matrix, self.dt, self.num_neighbors
        )
        return self.metrics

    def get_public_state(self) -> Dict[str, Any]:
        """Returns lightweight state for frontend rendering."""
        # Transfer data to CPU
        return self._extract_render_data(self.world)

    def get_agent_details(self, agent_id: int) -> Dict[str, Any]:
        """Returns deep introspection data for a specific agent."""
        if agent_id < 0 or agent_id >= self.max_agents:
            return {"error": "Invalid ID"}
        
        # We need to pull data from GPU
        # Ideally, we should operate on a snapshot or handle this carefully
        # For MVP, we access the JAX arrays directly which causes a sync
        
        active = bool(self.world.agents.meta.is_active[agent_id])
        if not active:
             return {"error": "Agent active=False"}

        meta = self.world.agents.meta
        phys = self.world.agents.physics
        
        return {
            "id": agent_id,
            "metrics": {
                "age": int(meta.age[agent_id]),
                "energy": float(meta.energy[agent_id]),
                "mass": float(meta.mass[agent_id]),
            },
            "species": int(meta.species_id[agent_id]),
            "pos": [float(phys.position[agent_id, 0]), float(phys.position[agent_id, 1])],
            "vel": [float(phys.velocity[agent_id, 0]), float(phys.velocity[agent_id, 1])],
        }

    def _extract_render_data(self, world):
        """Extracts data from JAX to Python Dict (Blocking Sync)."""
        # Doing this efficiently is key.
        agents = world.agents
        active_mask = np.array(agents.meta.is_active)
        indices = np.where(active_mask)[0]
        
        pos = np.array(agents.physics.position[indices])
        species = np.array(agents.meta.species_id[indices])
        
        agents_list = []
        for i, idx in enumerate(indices):
             agents_list.append({
                 "id": int(idx),
                 "x": float(pos[i, 0]),
                 "y": float(pos[i, 1]),
                 "s": int(species[i])
             })
             
        return {
            "step": int(world.env.step),
            "agents": agents_list,
            "metrics": {k: float(v) for k, v in self.metrics.items()} if hasattr(self, 'metrics') else {}
        }

    def _create_brain(self, obs_dim, action_dim, seed=0):
        # Adapted from main.py
        wiring = build_ncp_wiring(
            num_sensory=obs_dim,
            num_inter=24,
            num_command=8,
            num_motor=action_dim,
            rng_seed=seed,
        )
        brain = AgentBrain(
            obs_dim=obs_dim,
            action_dim=action_dim,
            num_sensory=obs_dim,
            num_inter=24,
            num_command=8,
            wiring=wiring,
        )
        
        rng = jax.random.PRNGKey(seed)
        h_i, h_c = brain.initialize_hidden(batch_size=1)
        dummy_obs = jnp.zeros((1, obs_dim))
        dummy_dt = jnp.ones((1, 1)) * 0.02
        params = brain.init(rng, h_i, h_c, dummy_obs, dummy_dt)
        return brain, params


# ──────────────────────────────────────────────
# Static JAX Step Function
# ──────────────────────────────────────────────

def simulation_step_logic(
    brain_apply_fn, # Pass the apply function explicitly
    world, brain_params, h_inter, h_command, sp_arrays, prey_matrix, dt, num_neighbors
):
    """The pure JAX step function."""
    agents = world.agents
    env = world.env
    rng = world.rng
    
    pos = agents.physics.position
    vel = agents.physics.velocity
    meta = agents.meta
    
    # 1. Environment
    season_phase, temperature = advance_season(env.season_phase)
    c4, c3, cover, rng_env = grow_vegetation(
        env.biomass_c4, env.biomass_c3, env.cover_density, season_phase, rng
    )
    scent_map = update_scent_map(
        env.scent_map, pos, meta.is_active, meta.species_id,
        world_bounds=100.0
    )

    # 2. Sensors
    observations = build_all_observations(
        pos, vel, meta.energy, meta.age, meta.is_active,
        meta.species_id, meta.mass, meta.max_energy, meta.reproductive_cooldown, meta.sex,
        c4, c3, cover, env.water_mask, scent_map,
        sp_arrays["visual_range"], sp_arrays["fov_degrees"],
        num_neighbors=num_neighbors,
        world_bounds=100.0
    )

    # 3. Brain
    time_delta = jnp.ones((pos.shape[0], 1)) * dt
    
    new_h_inter, new_h_command, actions = brain_apply_fn(
        brain_params, h_inter, h_command, observations, time_delta
    )
    
    acceleration = actions[:, :2]

    # 4. Physics
    new_pos, new_vel = apply_forces(
        pos, vel, acceleration, meta.is_active,
        sp_arrays["max_speed"],
        water_mask=env.water_mask,
        dt=dt,
        world_bounds=100.0,
    )

    # 5. Herbivory
    energy_gained_herb, new_c4, new_c3 = consume_vegetation(
        c4, c3, new_pos, meta.is_active, meta.species_id, meta.mass,
        world_bounds=100.0
    )

    # 6. Predation
    new_active, new_energies_pred, consumption = resolve_predation_batch(
        new_pos, new_vel, meta.is_active, 
        meta.species_id, meta.mass, meta.energy,
        prey_matrix, cover,
        rng=rng
    )
    
    current_energy_step = new_energies_pred 

    # 7. Metabolism
    final_energies, new_ages, final_active = update_metabolism(
        current_energy_step, meta.age, new_vel, new_active,
        energy_gained=energy_gained_herb,
        mass=meta.mass,
        max_energy=meta.max_energy,
        temperature=temperature
    )
    
    # 8. Stats
    total_food_vis = compute_total_food_grid(new_c4, new_c3)
    
    new_world = world._replace(
        agents=agents._replace(
            physics=agents.physics._replace(position=new_pos, velocity=new_vel),
            meta=agents.meta._replace(energy=final_energies, age=new_ages, is_active=final_active),
        ),
        env=env._replace(
            biomass_c4=new_c4, biomass_c3=new_c3, cover_density=cover,
            scent_map=scent_map, season_phase=season_phase, temperature=temperature,
            food_grid=total_food_vis, step=env.step + 1,
        ),
        rng=rng_env,
    )

    # Quick Metrics (JIT compatible)
    metrics = {
             "alive": jnp.sum(final_active),
             "biomass": jnp.sum(new_c4 + new_c3),
             "temp": temperature,
    }
    
    return new_world, new_h_inter, new_h_command, metrics

