"""Surrogate access for NAS-Bench-301 v1.0 (task A.1 / A.3).

`Surrogate` is the small interface the evaluator needs: genotype -> predicted validation
accuracy. `OfficialSurrogate` wraps the official `nasbench301` package (imported lazily).
The official example uses the v1.0 bundle `nb_models_1.0/xgb_v1.0`, calls
`load_ensemble(path)`, and predicts with `representation="genotype"`; the API documents
`with_noise=False` as the ensemble mean. The prediction's numeric accuracy scale remains
[verify] until the official models are queried.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import pickle
from pathlib import Path
from typing import Protocol
import warnings

import numpy as np

from .config import DEFAULT_DATA_DIR, SURROGATE_DIRNAME, SURROGATE_SUBDIR, SURROGATE_VERSION


class Surrogate(Protocol):
    def predict(self, genotype) -> float:
        """Predicted CIFAR-10 validation accuracy in percent (0..100), noise-free."""


class OfficialSurrogate:
    """Load only the official XGBoost ensemble, without importing unused GNN modules.

    NAS-Bench-301's public ``nasbench301`` import eagerly imports every predictor family,
    including GNN extensions that are not used by ``xgb_v1.0``. This adapter follows the
    official API's genotype mapping, fixed hyperparameters, ConfigSpace overrides, XGBoost
    member loading, and deterministic ensemble mean while keeping that unrelated import
    path out of the process.
    """

    def __init__(self, model_dir: str | Path | None = None):
        path = Path(model_dir) if model_dir else Path(DEFAULT_DATA_DIR) / SURROGATE_DIRNAME / SURROGATE_SUBDIR
        if not path.is_dir():
            raise FileNotFoundError(
                f"NAS-Bench-301 surrogate directory not found: {path}. "
                "Download nb301_models_v1.0 (docs/nasbench301_setup.md)."
            )
        try:
            import xgboost as xgb  # type: ignore
            import ConfigSpace  # type: ignore
            from ConfigSpace.read_and_write import json as configspace_json  # type: ignore
        except ImportError as exc:  # pragma: no cover - depends on the install
            raise ImportError(
                "The NB301 XGBoost adapter requires xgboost and ConfigSpace. Install "
                "requirements-nasbench301.txt. "
                f"Underlying import error: {exc}"
            ) from exc
        if xgb.__version__ != "1.7.6":
            raise RuntimeError(
                "The bundled NAS-Bench-301 models are legacy XGBoost pickle snapshots; "
                f"this adapter was verified with xgboost==1.7.6, found {xgb.__version__}. "
                "Install the pinned version from requirements-nasbench301.txt."
            )

        member_files = sorted(path.rglob("surrogate_model.model"))
        if not member_files:
            raise FileNotFoundError(
                f"No ensemble members named 'surrogate_model.model' under {path}. "
                "Re-extract the full official bundle while preserving its folders and filenames."
            )
        first_dir = member_files[0].parent
        try:
            model_config = json.loads((first_dir / "model_config.json").read_text(encoding="utf-8"))
            (first_dir / "data_config.json").read_text(encoding="utf-8")
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Invalid NAS-Bench-301 ensemble metadata in {first_dir}: {exc}") from exc
        if model_config.get("model") != "xgb":
            raise ValueError(f"Expected xgb_v1.0 members, found {model_config.get('model')!r}")

        spec = importlib.util.find_spec("nasbench301")
        if spec is None or spec.origin is None:
            raise ImportError("Install nasbench301==0.3 to provide its official ConfigSpace schema")
        package_dir = Path(spec.origin).parent
        schema = package_dir / "configspace.json"
        if not schema.is_file():
            raise FileNotFoundError(f"NAS-Bench-301 ConfigSpace schema is missing: {schema}")
        schema_data = json.loads(schema.read_text(encoding="utf-8"))
        # The bundled schema predates ConfigSpace's required explicit bounds for
        # normal_float. Its historical vectorization centers the mean at 0.5. Add
        # symmetric bounds (in log space for log parameters) to preserve that value.
        for hyperparameter in schema_data.get("hyperparameters", []):
            if hyperparameter.get("type") == "normal_float" and "lower" not in hyperparameter:
                mu, sigma = float(hyperparameter["mu"]), float(hyperparameter["sigma"])
                if hyperparameter.get("log", False):
                    hyperparameter["lower"] = mu / 10.0
                    hyperparameter["upper"] = mu * 10.0
                else:
                    hyperparameter["lower"] = mu - 4.0 * sigma
                    hyperparameter["upper"] = mu + 4.0 * sigma
        fixed_ranges = {
            "NetworkSelectorDatasetInfo:darts:layers": ("uniform_int", 1, 10000, 8),
            "SimpleLearningrateSchedulerSelector:cosine_annealing:T_max": ("uniform_int", 1, 10000, 100),
            "NetworkSelectorDatasetInfo:darts:init_channels": ("uniform_int", 1, 10000, 32),
            "SimpleLearningrateSchedulerSelector:cosine_annealing:eta_min": ("uniform_float", 0.0, 10000.0, 1e-8),
        }
        for hyperparameter in schema_data.get("hyperparameters", []):
            replacement = fixed_ranges.get(hyperparameter.get("name"))
            if replacement is not None:
                kind, lower, upper, default = replacement
                name = hyperparameter["name"]
                hyperparameter.clear()
                hyperparameter.update({"name": name, "type": kind, "lower": lower,
                                       "upper": upper, "default": default})
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="The field 'default' should be 'default_value' !")
            self._configspace = configspace_json.read(json.dumps(schema_data))
        self._fixed = self._read_fixed_hyperparameters(package_dir / "api.py")
        self._models = []
        for member_file in member_files:
            try:
                with member_file.open("rb") as stream:
                    self._models.append(pickle.load(stream))
            except Exception as exc:
                raise RuntimeError(f"Could not load XGBoost member {member_file}: {exc}") from exc
        self._xgb = xgb
        self.path = path.resolve()
        self.name = "xgb"
        self.version = SURROGATE_VERSION

    def predict(self, genotype) -> float:
        config = {**self._fixed, **self._genotype_to_config(genotype)}
        for key, value in tuple(config.items()):
            if value == "True":
                config[key] = True
            elif value == "False":
                config[key] = False
        import ConfigSpace  # type: ignore

        instance = ConfigSpace.Configuration(self._configspace, values=config)
        features = np.asarray(instance.get_array(), dtype=float).reshape(1, -1)
        features[np.isnan(features)] = -1
        matrix = self._xgb.DMatrix(features)
        values = [float(np.asarray(model.predict(matrix)).reshape(-1)[0]) for model in self._models]
        return float(np.mean(values))

    @staticmethod
    def _read_fixed_hyperparameters(api_path: Path) -> dict:
        """Read the official API's fixed settings without importing its eager GNN stack."""
        try:
            tree = ast.parse(api_path.read_text(encoding="utf-8"), filename=str(api_path))
        except OSError as exc:
            raise FileNotFoundError(f"Official NAS-Bench-301 API source is missing: {api_path}") from exc
        for node in tree.body:
            if isinstance(node, ast.Assign) and any(
                isinstance(target, ast.Name) and target.id == "fixed_hyperparameters"
                for target in node.targets
            ):
                value = ast.literal_eval(node.value)
                if isinstance(value, dict):
                    return value
        raise ValueError(f"Could not read fixed_hyperparameters from {api_path}")

    @staticmethod
    def _genotype_to_config(genotype) -> dict:
        """Match ``representations.convert_genotype_to_config`` from the official API."""
        result = {}
        base = "NetworkSelectorDatasetInfo:darts:"
        for cell_type in ("normal", "reduce"):
            cell = getattr(genotype, cell_type)
            start, n = 0, 2
            for node_index in range(4):
                end = start + n
                ops = cell[2 * node_index:2 * node_index + 2]
                for op_name, input_index in ops:
                    result[f"{base}edge_{cell_type}_{start + int(input_index)}"] = op_name
                if node_index != 0:
                    inputs = sorted(int(input_index) for _, input_index in ops)
                    result[f"{base}inputs_node_{cell_type}_{node_index + 2}"] = "_".join(map(str, inputs))
                start, n = end, n + 1
        return result
