"""Clean-clone contracts: input integrity, local imports, thin notebooks."""
import ast
import importlib.util
import json
import os
from pathlib import Path
import subprocess
import sys
import textwrap
import tomllib
import pytest
from data_io import PROJECT_ROOT, file_sha256, manage_inputs


def test_cluster_package_rejects_a_self_consistent_unapproved_response_set(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("build_package", PROJECT_ROOT / "cluster/build_package.py")
    builder = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(builder)
    monkeypatch.setattr(builder, "ROOT", tmp_path)
    for path in ("data/input/manifest.json", "data/input/detectors/manifest.json"):
        target = tmp_path / path
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("[]")
    library = tmp_path / builder.RESPONSES
    library.mkdir(parents=True)
    for i in range(48):
        (library / f"table_{i}.npz").write_bytes(b"old response")
    (library / "SHA256SUMS").write_text("".join(
        f"{file_sha256(f)}  {f.name}\n" for f in sorted(library.glob("*.npz"))
    ))
    with pytest.raises(ValueError, match="audited response v2"):
        builder._input_blobs()


def test_notebooks_have_no_local_functions_or_private_paths():
    script_names = {path.stem for path in (PROJECT_ROOT / 'scripts').glob('*.py')}
    script_names.add('encounter_api')
    notebook_paths = [path for folder in ('notebooks', 'examples')
                      for path in (PROJECT_ROOT / folder).rglob('*.ipynb')]
    for path in notebook_paths:
        nb = json.loads(path.read_text())
        # Saved outputs and metadata are published with the notebook source.
        serialized = json.dumps(nb)
        # Avoid pytest building a huge string diff from embedded PNG outputs.
        contains_private_path = any(prefix in serialized for prefix in ('/Users/', '/home/data/'))
        assert not contains_private_path, path
        for cell in nb['cells']:
            source = ''.join(cell['source'])
            if cell['cell_type'] == 'code':
                tree = ast.parse(source)
                assert not any(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)) for n in ast.walk(tree)), path
                for node in ast.walk(tree):
                    if isinstance(node, ast.ImportFrom) and node.module:
                        assert node.module.split('.')[0] not in script_names, path
                    if isinstance(node, ast.Import):
                        assert not any(n.name.split('.')[0] in script_names for n in node.names), path


def test_notebooks_configure_inputs_without_shell_settings():
    for folder in ("notebooks", "examples"):
        for path in (PROJECT_ROOT / folder).glob("*.ipynb"):
            for cell in json.loads(path.read_text())["cells"]:
                source = "".join(cell["source"])
                assert "CLOUD_CAPTURE_" not in source, path
                if cell["cell_type"] == "code":
                    for node in ast.walk(ast.parse(source)):
                        if isinstance(node, ast.Attribute):
                            assert node.attr not in {"environ", "getenv"}, path
                        if isinstance(node, ast.ImportFrom) and node.module == "os":
                            assert not any(a.name in {"environ", "getenv"} for a in node.names), path


def test_package_metadata_and_imports_without_top_level_aliases(tmp_path):
    config = tomllib.loads((PROJECT_ROOT / 'pyproject.toml').read_text())
    assert config['project']['license'] == 'MIT'
    assert config['project']['license-files'] == ['LICENSE']
    assert (PROJECT_ROOT / 'LICENSE').read_text().startswith('MIT License')
    layout = config['tool']['setuptools']
    assert layout['py-modules'] == []
    source = PROJECT_ROOT / layout['package-dir']['cloud_capture']
    # Exercise the editable layout without pytest's scripts/ search path. Both
    # modes see the same files, but a cached Numba environment names its module.
    script = textwrap.dedent("""\
        from pathlib import Path
        import importlib, importlib.util, pkgutil, sys
        source = Path(sys.argv[1]).resolve()
        if sys.argv[2] == 'package':
            for path in source.glob('*.py'):
                sys.modules[path.stem] = None
            sys.modules['encounter_api'] = None
            spec = importlib.util.spec_from_file_location('cloud_capture', source / '__init__.py')
            package = importlib.util.module_from_spec(spec)
            sys.modules[spec.name] = package
            spec.loader.exec_module(package)
            for info in pkgutil.walk_packages(package.__path__, spec.name + '.'):
                importlib.import_module(info.name)
            assert str(source) not in sys.path
            from cloud_capture import core, cloud_legacy_dop, cloud_legacy_refine
        else:
            sys.modules['cloud_capture'] = None
            sys.path.insert(0, str(source))
            import core, cloud_legacy_dop, cloud_legacy_refine
        # Reuse the direct CLI cache directory in package mode. Compiled
        # modules must not try to import their direct-script names there.
        import numpy as np
        values = cloud_legacy_dop._dense_vector(
            np.array([0.5]), 0., 1., np.ones(4), np.ones((1, 4)))
        np.testing.assert_array_equal(values, np.full((4, 1), 1.5))
        coords = cloud_legacy_refine._coordinates(np.zeros(4), np.ones(2))
        np.testing.assert_array_equal(coords, np.zeros(4))
        assert core.factorial(4) == 24
        """)
    for mode in ('direct', 'package'):
        subprocess.run(
            [sys.executable, '-I', '-c', script, str(source), mode], check=True,
            cwd=tmp_path, env=dict(os.environ, NUMBA_CACHE_DIR=str(tmp_path / 'numba')),
            timeout=90,
        )


def test_script_modules_and_public_functions_have_docstrings():
    for path in (PROJECT_ROOT / 'scripts').rglob('*.py'):
        tree = ast.parse(path.read_text())
        assert ast.get_docstring(tree), path
        public = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                public.extend(member for member in node.body if isinstance(member, ast.FunctionDef))
        for node in public:
            if not node.name.startswith('_'):
                assert ast.get_docstring(node), (path, node.name)


def test_input_import_verifies_and_never_overwrites(tmp_path):
    source = tmp_path / 'source'; source.mkdir(); (source/'table').write_bytes(b'known')
    root = tmp_path/'repo'; (root/'data/input').mkdir(parents=True)
    entry = dict(path='data/input/table',source_path='table',size=5,sha256=file_sha256(source/'table'),group='rates')
    (root/'data/input/manifest.json').write_text(json.dumps([entry]))
    assert manage_inputs('install-inputs',source=source,root=root)==1
    (root/'data/input/table').write_bytes(b'changed')
    with pytest.raises(ValueError,match='mismatched'):
        manage_inputs('install-inputs',source=source,root=root)
    assert (root/'data/input/table').read_bytes()==b'changed'


def test_input_bundle_round_trip_and_tamper_protection(tmp_path):
    from data_io import export_input_bundle, install_input_bundle
    import zipfile
    root = tmp_path / 'source'
    inputs = root / 'data/input'
    inputs.mkdir(parents=True)
    (inputs / 'table').write_bytes(b'scientific input')
    entry = dict(path='data/input/table', source_path='old/table', group='rates',
                 size=16, sha256=file_sha256(inputs / 'table'))
    (inputs / 'manifest.json').write_text(json.dumps([entry]))
    archive = tmp_path / 'inputs-v1.zip'
    assert export_input_bundle(archive, version='v1', root=root) == 1
    checksum = file_sha256(archive)
    duplicate = tmp_path / 'same-content.zip'
    export_input_bundle(duplicate, version='v1', root=root)
    assert file_sha256(duplicate) == checksum
    assert archive.with_suffix('.zip.sha256').read_text().split()[0] == checksum
    clone = tmp_path / 'clone'
    (clone / 'data/input').mkdir(parents=True)
    (clone / 'data/input/manifest.json').write_text(json.dumps([entry]))
    with pytest.raises(ValueError, match='SHA-256 mismatch'):
        install_input_bundle(archive, sha256='0'*64, root=clone)
    assert not (clone / 'data/input/table').exists()
    assert install_input_bundle(archive, sha256=checksum, root=clone) == 1
    assert (clone / 'data/input/table').read_bytes() == b'scientific input'
    assert install_input_bundle(archive, sha256=checksum, root=clone) == 1
    (clone / 'data/input/table').write_bytes(b'local edit')
    with pytest.raises(ValueError, match='Refusing to overwrite'):
        install_input_bundle(archive, sha256=checksum, root=clone)
    assert (clone / 'data/input/table').read_bytes() == b'local edit'
    with pytest.raises(FileExistsError):
        export_input_bundle(archive, version='v1', root=root)
    # A valid ZIP/checksum is insufficient: member bytes must match our manifest.
    corrupt = tmp_path / 'corrupt.zip'
    with zipfile.ZipFile(archive) as original, zipfile.ZipFile(corrupt, 'w') as altered:
        altered.writestr('bundle.json', original.read('bundle.json'))
        altered.writestr('data/input/table', b'x'*16)
    with pytest.raises(ValueError, match='member checksum'):
        install_input_bundle(corrupt, sha256=file_sha256(corrupt), root=clone)


def test_input_bundle_rejects_path_traversal(tmp_path):
    from data_io import install_input_bundle
    import zipfile
    root = tmp_path / 'clone'
    (root / 'data/input').mkdir(parents=True)
    (root / 'data/input/manifest.json').write_text('[]')
    archive = tmp_path / 'evil.zip'
    with zipfile.ZipFile(archive, 'w') as bundle:
        bundle.writestr('bundle.json', json.dumps(dict(schema_version=1, entries=[
            dict(path='data/input/../../escape', size=1, sha256='0'*64)])))
        bundle.writestr('data/input/../../escape', b'x')
    with pytest.raises(ValueError, match='Unsafe bundle path'):
        install_input_bundle(archive, sha256=file_sha256(archive), root=root)
    assert not (root / 'escape').exists()


def test_packed_summary_removes_machine_paths_without_changing_rates(tmp_path):
    import numpy as np
    from detection_scan_summary import pack_detection_summary, unpack_detection_summary

    project = tmp_path / 'project'
    run = project / 'data/output/rates/scan/point'
    run.mkdir(parents=True)
    (project / 'pyproject.toml').write_text('')
    metadata = {
        'run_id': 'point', 'parameters': {'xi': 3.0, 'beta': 1.0},
        'detector_configuration': {
            'table': str(project / 'data/input/detectors/table.npz'),
            'external_table': str(tmp_path / 'external/table.npz'),
            'table_sha256': 'a' * 64,
        },
        'contact': 'researcher@example.org',
        'notes': 'Inputs: ' + str(project / 'data/input'),
    }
    original = json.dumps(metadata)
    (run / 'metadata.json').write_text(original)
    values = np.array([1.25, np.nan])
    np.savez(run / 'rates.npz', fields=['rate', 'acceptance'],
             mean=values, batch_std=values / 2, stderr=values / 4,
             schema_version=6, n_samples=100, n_batches=2, samples_per_batch=50)
    summary = tmp_path / 'summary.npz'
    pack_detection_summary(run.parent, summary, expected_count=1)
    with np.load(summary, allow_pickle=False) as archive:
        assert archive['source_runs_dir'].item() == 'data/output/rates/scan'
        saved = json.loads(archive['metadata_json'][0])
        assert str(tmp_path) not in archive['metadata_json'][0]
        assert saved['contact'] == 'redacted@example.invalid'
        assert saved['parameters'] == metadata['parameters']
        assert saved['detector_configuration'] == {
            'table': 'data/input/detectors/table.npz',
            'external_table': 'table.npz', 'table_sha256': 'a' * 64,
        }
        for key, expected in [('mean', values), ('batch_std', values / 2), ('stderr', values / 4)]:
            np.testing.assert_array_equal(archive[key][0], expected)
    assert (run / 'metadata.json').read_text() == original
    unpack_detection_summary(summary, tmp_path / 'unpacked')
    with np.load(tmp_path / 'unpacked/point/rates.npz') as archive:
        np.testing.assert_array_equal(archive['mean'], values)


@pytest.mark.requires_data
def test_production_modules_come_from_this_checkout():
    import fast_rates, core, rate_population, cloud_qc
    for module in (fast_rates, core, rate_population, cloud_qc):
        assert Path(module.__file__).resolve().parent == PROJECT_ROOT/'scripts'


def test_rate_notebook_observational_bounds_require_posteriors():
    notebook = json.loads((PROJECT_ROOT/'notebooks/rate_analysis.ipynb').read_text())
    bounded_calls = 0
    for cell in notebook['cells']:
        if cell['cell_type'] != 'code':
            continue
        for call in ast.walk(ast.parse(''.join(cell['source']))):
            if not isinstance(call, ast.Call) or not isinstance(call.func, ast.Name):
                continue
            name = call.func.id
            assert name not in ('plot_lvk_exclusion_plane', 'plot_lvk_exclusion_plane_summary',
                                'plot_detection_rate_comparison')
            if name in ('plot_lvk_exclusion_plane_summary_posterior',
                        'plot_detection_rate_comparison_posterior'):
                assert any(kw.arg == 'posterior_limits' for kw in call.keywords)
                bounded_calls += 1
    assert bounded_calls > 0


def test_cloud_grid_notebook_does_not_plot_a_stale_or_missing_table(tmp_path, monkeypatch):
    """Rerunning setup after a missing download must clear the previous table."""
    import matplotlib

    notebook = json.loads((PROJECT_ROOT / "notebooks/cloud_evolution.ipynb").read_text())
    cells = ["".join(c["source"]) for c in notebook["cells"] if c["cell_type"] == "code"]
    setup = next(c for c in cells if "TABLE_MODEL = " in c)
    plot = next(c for c in cells if "self-interaction_full_grid_qc.pdf" in c)
    from cloud_capture import data_io
    monkeypatch.setattr(data_io, "OUTPUT_DIR", tmp_path / "output")
    monkeypatch.setattr(data_io, "FIGURES_DIR", tmp_path / "figures")
    monkeypatch.setenv("CLOUD_CAPTURE_HISTORICAL", "1")
    monkeypatch.setenv("CLOUD_CAPTURE_QC_TABLE", str(tmp_path / "other.npz"))
    namespace = {"table_view": object()}
    with matplotlib.rc_context():
        exec(setup, namespace)
        assert namespace["TABLE_FILE"].name == "qc_table_alpha_f_chi_legacy_v2.npz"
        assert namespace["TABLE_FILE"].is_relative_to(tmp_path / "output")
        assert namespace["table_view"] is None
        exec(plot, namespace)
    assert not list(tmp_path.rglob("*.pdf"))


def test_manuscript_inventory_has_executable_notebook_producers():
    """Check manuscript producers and the separate joint-rate diagnostic."""
    import re
    from unittest.mock import Mock, patch

    inventory = (PROJECT_ROOT / "docs/paper_figures.md").read_text()
    entries = re.findall(r"\| `([^`]+\.pdf)` \| `([^`]+\.ipynb)` \|", inventory)
    assert len(entries) == len({name for name, _ in entries}) == 30
    diagnostic = ("third_body_veto_joint.pdf", "rate_analysis.ipynb")
    assert diagnostic not in entries
    assert ("third_body_veto_all_selections.pdf", "rate_analysis.ipynb") in entries
    for name in ("pre_capture_flybys_joint_10rB.pdf", "pre_capture_flybys_joint_30rB.pdf",
                 "pre_capture_depletion_joint_O4.pdf"):
        assert (name, "rate_analysis.ipynb") in entries
    assert ("borderline_event_posteriors.pdf", "probabilities.ipynb") in entries
    entries.append(diagnostic)
    for notebook in {nb for _, nb in entries}:
        required = {name for name, nb in entries if nb == notebook}
        cells = json.loads((PROJECT_ROOT / "notebooks" / notebook).read_text())["cells"]
        for cell in cells:
            if cell["cell_type"] != "code":
                continue
            source = "".join(cell["source"])
            tree = ast.parse(source)
            names = required.intersection(node.value for node in ast.walk(tree)
                                          if isinstance(node, ast.Constant))
            if "plot_flyby_histograms(" in source:
                # The histogram cell builds its filenames from the weighting and radius.
                with patch("cloud_capture.plot_third_body.plot_flyby_histograms") as plot:
                    exec(source, dict(RUN_FLYBYS=True, flyby_samples=[], FIGURE_DIR=Path("."),
                                      display=Mock(), plt=Mock()))
                saved = plot.return_value.savefig.call_args_list
                names.update(required.intersection(call.args[0].name for call in saved))
            if not names:
                continue
            images = sum(bool(out.get("data", {}).get("image/png")) for out in cell["outputs"])
            assert images >= len(names), (notebook, names)
            required -= names
        assert not required, (notebook, required)


def test_gn_notebook_creates_figure_directory(tmp_path, monkeypatch):
    """A fresh clone has no generated GN figure directory."""
    import matplotlib as mpl

    cells = json.loads((PROJECT_ROOT / "notebooks/GN_model.ipynb").read_text())["cells"]
    setup = next(c for c in cells if c["cell_type"] == "code")
    (tmp_path / "scripts").mkdir()
    (tmp_path / "scripts/gn_model.py").touch()
    monkeypatch.chdir(tmp_path)
    with mpl.rc_context():
        exec("".join(setup["source"]), {})
    assert (tmp_path / "figures/gn_model").is_dir()
