#!/usr/bin/env python3
"""Benchmark NES VMC step times for a fixed set of hardcoded systems."""

from __future__ import annotations

import argparse
import csv
import gc
import time
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median, pstdev
from typing import Callable

import jax
import jax.numpy as jnp
import kfac_jax
import ml_collections
import optax

from ferminet import (
    base_config,
    constants,
    envelopes,
    hamiltonian,
    mcmc,
    networks,
    psiformer,
    train,
)
from ferminet import loss as qmc_loss_functions
from ferminet.configs.excited import (
    atoms,
    carbon_dimer,
    oscillator,
    presets,
    twisted_ethylene,
)
from ferminet.utils import system, utils

jax.config.update("jax_default_matmul_precision", "float32")


REPO_ROOT = Path(__file__).resolve().parent
DEFAULT_OUTPUT_PATH = REPO_ROOT / "benchmark_outputs" / "nes_step_times.csv"
DEFAULT_WALKERS = 100
LARGE_ATOM_WALKERS = 4000
LARGE_C2_WALKERS = 1000
C2_BOND_LENGTH_BOHR = 1.8807
C2_EQUILIBRIUM_BOHR = 1.244 * 1.88973


@dataclass(frozen=True)
class BenchmarkSpec:
    label: str
    build_config: Callable[[], ml_collections.ConfigDict]
    walker_counts: tuple[int, ...] = (DEFAULT_WALKERS,)


@dataclass
class BenchmarkState:
    cfg: ml_collections.ConfigDict
    step: train.Step
    data: networks.FermiNetData
    params: networks.ParamTree
    opt_state: train.OptimizerState | None
    sharded_key: jax.Array
    mcmc_width: jax.Array
    device_kind: str


def _finalise_benchmark_config(
    cfg: ml_collections.ConfigDict,
) -> ml_collections.ConfigDict:
    """Applies benchmark-wide overrides and resolves the system."""
    cfg.update_from_flattened_dict(presets.psiformer)
    cfg.batch_size = DEFAULT_WALKERS
    cfg.pretrain.iterations = 0
    cfg.mcmc.burn_in = 0
    cfg.optim.objective = "vmc"
    cfg.optim.spin_energy = 0.0
    return base_config.resolve(cfg)


def make_atom_config(symbol: str, states: int) -> ml_collections.ConfigDict:
    cfg = atoms.get_config()
    cfg.system.atom = symbol
    cfg.system.states = states
    return _finalise_benchmark_config(cfg)


def make_oscillator_config(
    molecule_name: str,
    states: int = 5,
) -> ml_collections.ConfigDict:
    cfg = oscillator.get_config()
    cfg.system.molecule_name = molecule_name
    cfg.system.states = states
    return _finalise_benchmark_config(cfg)


def make_carbon_dimer_config(n_states: int = 12) -> ml_collections.ConfigDict:
    cfg = carbon_dimer.get_config()
    cfg.system.equilibrium_multiple = C2_BOND_LENGTH_BOHR / C2_EQUILIBRIUM_BOHR
    cfg.system.states = n_states
    return _finalise_benchmark_config(cfg)


def make_ethylene_config() -> ml_collections.ConfigDict:
    cfg = twisted_ethylene.get_config()
    cfg.system.molecule_name = "planar"
    cfg.system.twist.tau = 0.0
    cfg.system.twist.phi = 0.0
    cfg.system.states = 2
    return _finalise_benchmark_config(cfg)


def build_benchmarks() -> dict[str, BenchmarkSpec]:
    return {
        # "li": BenchmarkSpec("Li", lambda: make_atom_config("Li", 10)),
        "be1": BenchmarkSpec(
            "Be (1 state)",
            lambda: make_atom_config("Be", 1),
            walker_counts=(LARGE_ATOM_WALKERS,),
        ),
        "be10": BenchmarkSpec(
            "Be (10 states)",
            lambda: make_atom_config("Be", 10),
            walker_counts=(LARGE_ATOM_WALKERS,),
        ),
        # "be2": BenchmarkSpec(
        #     "Be (2 states)",
        #     lambda: make_atom_config("Be", 2),
        #     walker_counts=(DEFAULT_WALKERS, LARGE_ATOM_WALKERS),
        # ),
        # "b": BenchmarkSpec("B", lambda: make_atom_config("B", 10)),
        # "c": BenchmarkSpec("C", lambda: make_atom_config("C", 10)),
        # "n": BenchmarkSpec("N", lambda: make_atom_config("N", 10)),
        # "o": BenchmarkSpec("O", lambda: make_atom_config("O", 10)),
        # "f": BenchmarkSpec("F", lambda: make_atom_config("F", 10)),
        # "ne": BenchmarkSpec("Ne", lambda: make_atom_config("Ne", 10)),
        "be33": BenchmarkSpec(
            "Be (33 states)",
            lambda: make_atom_config("Be", 33),
            walker_counts=(LARGE_ATOM_WALKERS,),
        ),
        # "bh": BenchmarkSpec("BH", lambda: make_oscillator_config("BH")),
        # "hcl": BenchmarkSpec("HCl", lambda: make_oscillator_config("HCl")),
        # "h2o": BenchmarkSpec("H2O", lambda: make_oscillator_config("H2O")),
        # "h2s": BenchmarkSpec("H2S", lambda: make_oscillator_config("H2S")),
        # "bf": BenchmarkSpec("BF", lambda: make_oscillator_config("BF")),
        # "co": BenchmarkSpec("CO", lambda: make_oscillator_config("CO")),
        # "c2h4": BenchmarkSpec("C2H4", lambda: make_oscillator_config("C2H4")),
        # "ch2o": BenchmarkSpec("CH2O", lambda: make_oscillator_config("CH2O")),
        # "ch2s": BenchmarkSpec("CH2S", lambda: make_oscillator_config("CH2S")),
        # "nho": BenchmarkSpec("HNO", lambda: make_oscillator_config("HNO")),
        # "hcf": BenchmarkSpec("HCF", lambda: make_oscillator_config("HCF")),
        # "h2csi": BenchmarkSpec("H2CSi", lambda: make_oscillator_config("H2CSi")),
        "c2_12": BenchmarkSpec(
            "C2 (R=1.8807 bohr, 12 states)",
            lambda: make_carbon_dimer_config(n_states=12),
            walker_counts=(LARGE_C2_WALKERS,),
        ),
        "c2_gs": BenchmarkSpec(
            "C2 (R=1.8807 bohr)",
            lambda: make_carbon_dimer_config(n_states=1),
            walker_counts=(LARGE_C2_WALKERS,),
        ),
        "c2_8": BenchmarkSpec(
            "C2 (R=1.8807 bohr, 8 states)",
            lambda: make_carbon_dimer_config(n_states=8),
            walker_counts=(LARGE_C2_WALKERS,),
        ),
        # "ethylene": BenchmarkSpec(
        #     "Ethylene (torsion 0 deg)",
        #     make_ethylene_config,
        #     walker_counts=(DEFAULT_WALKERS, LARGE_C2_WALKERS),
        # ),
    }


BENCHMARKS = build_benchmarks()


def parse_walker_counts(text: str, flag_name: str) -> tuple[int, ...]:
    """Parses a comma-separated walker-count list."""
    values: list[int] = []
    for part in text.split(","):
        stripped = part.strip()
        if not stripped:
            raise ValueError(
                f"Invalid {flag_name} value {text!r}. Empty walker count found."
            )
        try:
            value = int(stripped)
        except ValueError as exc:
            raise ValueError(
                f"Invalid {flag_name} value {text!r}. Walker counts must be integers."
            ) from exc
        if value <= 0:
            raise ValueError(
                f"Invalid {flag_name} value {text!r}. Walker counts must be positive."
            )
        values.append(value)
    if not values:
        raise ValueError(
            f"Invalid {flag_name} value {text!r}. At least one walker count is required."
        )
    return tuple(values)


def parse_batch_size_overrides(
    values: list[str],
) -> dict[str, tuple[int, ...]]:
    """Parses repeated TARGET=SIZE[,SIZE...] overrides from the command line."""
    overrides: dict[str, tuple[int, ...]] = {}
    for value in values:
        target, sep, walker_text = value.partition("=")
        if not sep:
            raise ValueError(
                f"Invalid --batch-size-override value {value!r}. Expected TARGET=SIZE[,SIZE...]."
            )
        overrides[target] = parse_walker_counts(walker_text, "--batch-size-override")
    return overrides


def get_walker_counts(
    spec: BenchmarkSpec,
    args: argparse.Namespace,
    target: str,
) -> tuple[int, ...]:
    """Returns the walker counts to benchmark for a target."""
    if target in args.batch_size_overrides:
        return args.batch_size_overrides[target]

    values: list[int] = []
    seen: set[int] = set()
    for walker_count in spec.walker_counts:
        resolved = args.batch_size if walker_count == DEFAULT_WALKERS else walker_count
        if resolved not in seen:
            seen.add(resolved)
            values.append(resolved)
    return tuple(values)


def get_exception_messages(exc: BaseException) -> list[str]:
    """Returns the exception message chain for an error."""
    messages: list[str] = []
    seen: set[int] = set()
    current: BaseException | None = exc
    while current is not None and id(current) not in seen:
        seen.add(id(current))
        message = str(current).strip()
        if message:
            messages.append(message)
        current = current.__cause__ or current.__context__
    return messages


def is_oom_or_cuda_error(exc: BaseException) -> bool:
    """Returns true when the exception looks like a CUDA or OOM failure."""
    if isinstance(exc, MemoryError):
        return True
    error_text = " | ".join(get_exception_messages(exc)).lower()
    markers = (
        "out of memory",
        "oom",
        "resource exhausted",
        "resource_exhausted",
        "failed to allocate",
        "cuda",
        "cudnn",
        "cublas",
        "cuinit",
    )
    return any(marker in error_text for marker in markers)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Benchmark NES VMC step times for hardcoded systems.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "targets",
        nargs="*",
        help="Targets to run. If omitted, run all targets.",
    )
    parser.add_argument("--list", action="store_true", help="List available targets.")
    parser.add_argument("--steps", type=int, default=10, help="Measured VMC steps.")
    parser.add_argument(
        "--warmup-steps",
        type=int,
        default=3,
        help="Unmeasured VMC steps after the first compile step.",
    )
    parser.add_argument("--seed", type=int, default=0, help="Base random seed.")
    parser.add_argument(
        "--optimizer",
        choices=("config", "none", "adam", "lamb", "kfac"),
        default="config",
        help="Override the optimizer from the config.",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=DEFAULT_WALKERS,
        help="Default walker count used in place of the built-in 100-walker setting.",
    )
    parser.add_argument(
        "--batch-size-override",
        action="append",
        default=[],
        metavar="TARGET=SIZE[,SIZE...]",
        help="Override the walker counts for a specific target. May be repeated.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=DEFAULT_OUTPUT_PATH,
        help="CSV file for the results.",
    )
    args = parser.parse_args()
    if args.steps <= 0:
        parser.error("--steps must be positive.")
    if args.warmup_steps < 0:
        parser.error("--warmup-steps must be non-negative.")
    if args.batch_size <= 0:
        parser.error("--batch-size must be positive.")
    try:
        args.batch_size_overrides = parse_batch_size_overrides(args.batch_size_override)
    except ValueError as error:
        parser.error(str(error))
    return args


def _make_feature_layer(
    cfg: ml_collections.ConfigDict,
    charges: jax.Array,
) -> networks.FeatureLayer:
    if cfg.network.make_feature_layer_fn:
        raise NotImplementedError(
            "Custom feature layers are not used in this benchmark."
        )
    return networks.make_ferminet_features(
        natoms=charges.shape[0],
        nspins=cfg.system.electrons,
        ndim=cfg.system.ndim,
        rescale_inputs=cfg.network.get("rescale_inputs", False),
    )


def _make_envelope(cfg: ml_collections.ConfigDict) -> envelopes.Envelope:
    if cfg.network.make_envelope_fn:
        raise NotImplementedError("Custom envelopes are not used in this benchmark.")
    return envelopes.make_isotropic_envelope()


def _make_network(
    cfg: ml_collections.ConfigDict,
    charges: jax.Array,
) -> networks.Network:
    feature_layer = _make_feature_layer(cfg, charges)
    envelope = _make_envelope(cfg)
    if cfg.network.get("complex", False):
        raise NotImplementedError("Complex-valued networks are not supported here.")

    if cfg.network.network_type == "ferminet":
        return networks.make_fermi_net(
            cfg.system.electrons,
            charges,
            ndim=cfg.system.ndim,
            determinants=cfg.network.determinants,
            states=cfg.system.states,
            envelope=envelope,
            feature_layer=feature_layer,
            jastrow=cfg.network.get("jastrow", "default"),
            bias_orbitals=cfg.network.bias_orbitals,
            full_det=cfg.network.full_det,
            rescale_inputs=cfg.network.get("rescale_inputs", False),
            complex_output=False,
            **cfg.network.ferminet,
        )

    if cfg.network.network_type == "psiformer":
        return psiformer.make_fermi_net(
            cfg.system.electrons,
            charges,
            ndim=cfg.system.ndim,
            determinants=cfg.network.determinants,
            states=cfg.system.states,
            envelope=envelope,
            feature_layer=feature_layer,
            jastrow=cfg.network.get("jastrow", "default"),
            bias_orbitals=cfg.network.bias_orbitals,
            rescale_inputs=cfg.network.get("rescale_inputs", False),
            complex_output=False,
            **cfg.network.psiformer,
        )

    raise ValueError(f"Unsupported network type: {cfg.network.network_type}")


def _make_loss(
    cfg: ml_collections.ConfigDict,
    signed_network: networks.FermiNetLike,
    charges: jax.Array,
) -> qmc_loss_functions.LossFn:
    if cfg.optim.objective != "vmc":
        raise ValueError(f'Expected NES objective "vmc", got {cfg.optim.objective!r}.')
    if cfg.optim.get("spin_energy", 0.0) != 0.0:
        raise ValueError("Spin penalties are disabled in this benchmark.")
    if cfg.system.make_local_energy_fn:
        raise NotImplementedError("Custom local energy functions are not used here.")

    if cfg.system.states:
        logabs_network = utils.select_output(
            networks.make_total_ansatz(
                signed_network, cfg.system.states, complex_output=False
            ),
            1,
        )
    else:
        logabs_network = lambda *args, **kwargs: signed_network(*args, **kwargs)[1]

    local_energy = hamiltonian.local_energy(
        f=signed_network,
        charges=charges,
        nspins=cfg.system.electrons,
        use_scan=False,
        complex_output=False,
        laplacian_method=cfg.optim.get("laplacian", "default"),
        states=cfg.system.states,
        state_specific=False,
        pp_type=cfg.system.get("pp", {"type": "ccecp"}).get("type"),
        pp_symbols=(
            cfg.system.get("pp", {"symbols": None}).get("symbols")
            if cfg.system.get("use_pp")
            else None
        ),
    )
    return qmc_loss_functions.make_loss(
        logabs_network,
        local_energy,
        clip_local_energy=cfg.optim.clip_local_energy,
        clip_from_median=cfg.optim.clip_median,
        center_at_clipped_energy=cfg.optim.center_at_clip,
        complex_output=False,
        max_vmap_batch_size=cfg.optim.get("max_vmap_batch_size", 0),
    )


def _make_optimizer_and_step(
    cfg: ml_collections.ConfigDict,
    evaluate_loss: qmc_loss_functions.LossFn,
    mcmc_step: Callable[..., tuple[networks.FermiNetData, jax.Array]],
    params: networks.ParamTree,
    data: networks.FermiNetData,
    sharded_key: jax.Array,
) -> tuple[train.Step, train.OptimizerState | None]:
    def learning_rate_schedule(t_: jax.Array) -> jax.Array:
        return cfg.optim.lr.rate * jnp.power(
            1.0 / (1.0 + (t_ / cfg.optim.lr.delay)),
            cfg.optim.lr.decay,
        )

    if cfg.optim.optimizer == "none":
        return train.make_training_step(
            mcmc_step=mcmc_step,
            optimizer_step=train.make_loss_step(evaluate_loss),
        ), None

    if cfg.optim.optimizer == "adam":
        optimizer = optax.chain(
            optax.scale_by_adam(**cfg.optim.adam),
            optax.scale_by_schedule(learning_rate_schedule),
            optax.scale(-1.0),
        )
        opt_state = jax.pmap(optimizer.init)(params)
        step = train.make_training_step(
            mcmc_step=mcmc_step,
            optimizer_step=train.make_opt_update_step(evaluate_loss, optimizer),
            reset_if_nan=cfg.optim.reset_if_nan,
        )
        return step, opt_state

    if cfg.optim.optimizer == "lamb":
        optimizer = optax.chain(
            optax.clip_by_global_norm(1.0),
            optax.scale_by_adam(eps=1e-7),
            optax.scale_by_trust_ratio(),
            optax.scale_by_schedule(learning_rate_schedule),
            optax.scale(-1.0),
        )
        opt_state = jax.pmap(optimizer.init)(params)
        step = train.make_training_step(
            mcmc_step=mcmc_step,
            optimizer_step=train.make_opt_update_step(evaluate_loss, optimizer),
            reset_if_nan=cfg.optim.reset_if_nan,
        )
        return step, opt_state

    if cfg.optim.optimizer == "kfac":
        optimizer = kfac_jax.Optimizer(
            jax.value_and_grad(evaluate_loss, argnums=0, has_aux=True),
            l2_reg=cfg.optim.kfac.l2_reg,
            norm_constraint=cfg.optim.kfac.norm_constraint,
            value_func_has_aux=True,
            value_func_has_rng=True,
            learning_rate_schedule=learning_rate_schedule,
            curvature_ema=cfg.optim.kfac.cov_ema_decay,
            inverse_update_period=cfg.optim.kfac.invert_every,
            min_damping=cfg.optim.kfac.min_damping,
            num_burnin_steps=0,
            register_only_generic=cfg.optim.kfac.register_only_generic,
            estimation_mode="fisher_exact",
            multi_device=True,
            pmap_axis_name=constants.PMAP_AXIS_NAME,
        )
        _, subkeys = kfac_jax.utils.p_split(sharded_key)
        opt_state = optimizer.init(params, subkeys, data)
        step = train.make_kfac_training_step(
            mcmc_step=mcmc_step,
            damping=cfg.optim.kfac.damping,
            optimizer=optimizer,
            reset_if_nan=cfg.optim.reset_if_nan,
        )
        return step, opt_state

    raise ValueError(f"Unsupported optimizer: {cfg.optim.optimizer}")


def prepare_benchmark(
    cfg: ml_collections.ConfigDict,
    seed: int,
) -> BenchmarkState:
    num_devices = jax.local_device_count()
    num_hosts = jax.device_count() // num_devices
    if cfg.batch_size % (num_devices * num_hosts) != 0:
        raise ValueError(
            f"Walker count {cfg.batch_size} must be divisible by the total "
            f"number of devices ({num_devices * num_hosts})."
        )

    if cfg.system.pyscf_mol:
        cfg.update(system.pyscf_mol_to_internal_representation(cfg.system.pyscf_mol))

    num_states = cfg.system.states or 1
    host_batch_size = cfg.batch_size // num_hosts
    device_batch_size = host_batch_size // num_devices
    total_host_batch_size = host_batch_size * num_states
    data_shape = (num_devices, device_batch_size)

    atoms_array = jnp.stack([jnp.array(atom.coords) for atom in cfg.system.molecule])
    charges = jnp.array([atom.charge for atom in cfg.system.molecule])
    batch_atoms = jnp.tile(atoms_array[None, ...], [device_batch_size, 1, 1])
    batch_atoms = kfac_jax.utils.replicate_all_local_devices(
        batch_atoms,
        axis_name=constants.PMAP_AXIS_NAME,
    )
    batch_charges = jnp.tile(charges[None, ...], [device_batch_size, 1])
    batch_charges = kfac_jax.utils.replicate_all_local_devices(
        batch_charges,
        axis_name=constants.PMAP_AXIS_NAME,
    )

    if cfg.system.pyscf_mol:
        cfg.system.pyscf_mol.build()
        core_electrons = {
            atom: ecp_table[0]
            for atom, ecp_table in cfg.system.pyscf_mol._ecp.items()  # pylint: disable=protected-access
        }
    else:
        core_electrons = {}

    network = _make_network(cfg, charges)
    key = jax.random.PRNGKey(seed)
    key, subkey = jax.random.split(key)
    params = network.init(subkey)
    params = kfac_jax.utils.replicate_all_local_devices(
        params,
        axis_name=constants.PMAP_AXIS_NAME,
    )

    signed_network = network.apply
    if cfg.system.states:
        logabs_network = utils.select_output(
            networks.make_total_ansatz(
                signed_network, cfg.system.states, complex_output=False
            ),
            1,
        )
    else:
        logabs_network = lambda *args, **kwargs: signed_network(*args, **kwargs)[1]
    batch_network = jax.vmap(
        logabs_network,
        in_axes=(None, 0, 0, 0, 0),
        out_axes=0,
    )

    key, subkey = jax.random.split(key)
    subkey = jax.random.fold_in(subkey, jax.process_index())
    positions, spins = train.init_electrons(
        subkey,
        cfg.system.molecule,
        cfg.system.electrons,
        batch_size=total_host_batch_size,
        init_width=cfg.mcmc.init_width,
        core_electrons=core_electrons,
    )
    positions = jnp.reshape(positions, data_shape + (-1,))
    positions = kfac_jax.utils.broadcast_all_local_devices(
        positions,
        axis_name=constants.PMAP_AXIS_NAME,
    )
    spins = jnp.reshape(spins, data_shape + (-1,))
    spins = kfac_jax.utils.broadcast_all_local_devices(
        spins,
        axis_name=constants.PMAP_AXIS_NAME,
    )
    data = networks.FermiNetData(
        positions=positions,
        spins=spins,
        atoms=batch_atoms,
        charges=batch_charges,
    )

    atoms_to_mcmc = atoms_array if cfg.mcmc.scale_by_nuclear_distance else None
    mcmc_step = mcmc.make_mcmc_step(
        batch_network,
        device_batch_size,
        steps=cfg.mcmc.steps,
        atoms=atoms_to_mcmc,
        blocks=cfg.mcmc.blocks * num_states,
    )
    evaluate_loss = _make_loss(cfg, signed_network, charges)
    sharded_key = kfac_jax.utils.make_different_rng_key_on_all_devices(key)
    step, opt_state = _make_optimizer_and_step(
        cfg,
        evaluate_loss,
        mcmc_step,
        params,
        data,
        sharded_key,
    )
    mcmc_width = kfac_jax.utils.replicate_all_local_devices(
        jnp.asarray(cfg.mcmc.move_width)
    )
    return BenchmarkState(
        cfg=cfg,
        step=step,
        data=data,
        params=params,
        opt_state=opt_state,
        sharded_key=sharded_key,
        mcmc_width=mcmc_width,
        device_kind=jax.devices()[0].device_kind,
    )


def run_single_step(
    state: BenchmarkState,
) -> tuple[BenchmarkState, jax.Array, jax.Array]:
    sharded_key, subkeys = kfac_jax.utils.p_split(state.sharded_key)
    data, params, opt_state, loss, _, pmove = state.step(
        state.data,
        state.params,
        state.opt_state,
        subkeys,
        state.mcmc_width,
    )
    jax.block_until_ready((data.positions, loss, pmove))
    state.data = data
    state.params = params
    state.opt_state = opt_state
    state.sharded_key = sharded_key
    return state, loss, pmove


def benchmark_target(
    target: str,
    spec: BenchmarkSpec,
    args: argparse.Namespace,
    walker_count: int,
    seed_offset: int,
) -> dict[str, object]:
    cfg: ml_collections.ConfigDict | None = None
    state: BenchmarkState | None = None
    try:
        cfg = spec.build_config()
        if args.optimizer != "config":
            cfg.optim.optimizer = args.optimizer
        cfg.batch_size = walker_count

        print(
            f"[{target}, walkers={walker_count}] {spec.label}: "
            f"network={cfg.network.network_type}, "
            f"optimizer={cfg.optim.optimizer}, "
            f"states={cfg.system.states}, "
            f"compile + {args.warmup_steps} warmup steps + {args.steps} measured steps",
        )

        state = prepare_benchmark(cfg, args.seed + seed_offset)

        state, _, _ = run_single_step(state)
        for _ in range(args.warmup_steps):
            state, _, _ = run_single_step(state)

        times: list[float] = []
        for _ in range(args.steps):
            start = time.perf_counter()
            state, _, _ = run_single_step(state)
            times.append(time.perf_counter() - start)

        num_states = cfg.system.states or 1
        row: dict[str, object] = {
            "target": target,
            "label": spec.label,
            "status": "ok",
            "error": "",
            "network": cfg.network.network_type,
            "optimizer": cfg.optim.optimizer,
            "walkers": walker_count,
            "states": num_states,
            "total_electron_configs": walker_count * num_states,
            "mcmc_steps": cfg.mcmc.steps,
            "effective_mcmc_blocks": cfg.mcmc.blocks * num_states,
            "device": state.device_kind,
            "mean_s": mean(times),
            "std_s": pstdev(times) if len(times) > 1 else 0.0,
            "median_s": median(times),
            "min_s": min(times),
            "max_s": max(times),
        }
        for index, value in enumerate(times, start=1):
            row[f"step_{index:02d}_s"] = value

        print(
            f"[{target}, walkers={walker_count}] mean={row['mean_s']:.6f}s "
            f"median={row['median_s']:.6f}s "
            f"min={row['min_s']:.6f}s "
            f"max={row['max_s']:.6f}s",
        )
        return row
    except Exception as exc:
        if not is_oom_or_cuda_error(exc):
            raise
        error = " | ".join(get_exception_messages(exc))
        print(
            f"[{target}, walkers={walker_count}] skipping after OOM/CUDA error: {error}"
        )
        num_states = int(cfg.system.states) if cfg is not None else ""
        return {
            "target": target,
            "label": spec.label,
            "status": "skipped",
            "error": error,
            "network": cfg.network.network_type if cfg is not None else "",
            "optimizer": cfg.optim.optimizer if cfg is not None else args.optimizer,
            "walkers": walker_count,
            "states": num_states,
            "total_electron_configs": walker_count * num_states
            if isinstance(num_states, int)
            else "",
        }
    finally:
        del state, cfg
        gc.collect()
        jax.clear_caches()


def write_csv(path: Path, rows: list[dict[str, object]], steps: int) -> None:
    fieldnames = [
        "target",
        "label",
        "status",
        "error",
        "network",
        "optimizer",
        "walkers",
        "states",
        "total_electron_configs",
        "mcmc_steps",
        "effective_mcmc_blocks",
        "device",
        "mean_s",
        "std_s",
        "median_s",
        "min_s",
        "max_s",
    ]
    fieldnames.extend(f"step_{index:02d}_s" for index in range(1, steps + 1))

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()

    targets = args.targets or list(BENCHMARKS)
    unknown_targets = [target for target in targets if target not in BENCHMARKS]
    if unknown_targets:
        available = ", ".join(BENCHMARKS)
        unknown = ", ".join(unknown_targets)
        raise ValueError(f"Unknown targets: {unknown}. Available targets: {available}.")
    unknown_overrides = sorted(
        target for target in args.batch_size_overrides if target not in BENCHMARKS
    )
    if unknown_overrides:
        available = ", ".join(BENCHMARKS)
        unknown = ", ".join(unknown_overrides)
        raise ValueError(
            f"Unknown --batch-size-override targets: {unknown}. "
            f"Available targets: {available}."
        )

    if args.list:
        for target in targets:
            spec = BENCHMARKS[target]
            print(
                f"{target:<10} walkers={list(get_walker_counts(spec, args, target))} {spec.label}"
            )
        return

    rows: list[dict[str, object]] = []
    seed_offset = 0
    for target in targets:
        spec = BENCHMARKS[target]
        for walker_count in get_walker_counts(spec, args, target):
            rows.append(benchmark_target(target, spec, args, walker_count, seed_offset))
            seed_offset += 1
            write_csv(args.output_csv, rows, args.steps)

    print(f"Wrote {len(rows)} rows to {args.output_csv}")


if __name__ == "__main__":
    main()
