# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this
repository.

## Operational and thinking guidelines

### Planning

For new features and non-trivial changes, ask me focused follow-up questions until we share a
clear understanding of the problem, requirements, constraints, and success criteria.
Build on answers already given, investigate facts yourself, and resolve material ambiguities
before implementing.
For small fixes, reviews, explanations, and read-only work, proceed directly unless such
ambiguity remains.

### General coding and thinking instructions

1. Understand the affected code and its callers before changing it.
Prefer fixing the underlying cause and reusing existing code over adding workarounds or parallel
implementations.

2. Prefer the smallest change that solves the problem cleanly.
Balance correctness, readability, conciseness, and long-term maintainability.
A broader refactor is worthwhile when it removes a concrete source of complexity, duplication, or
recurring bugs.
Explain the benefit and discuss substantial scope increases before implementing them.
Avoid speculative abstractions and flexibility for hypothetical future needs.

3. Keep unrelated code untouched.
Surface separate design concerns without folding them into the current change.

4. State uncertainty explicitly and distinguish checked facts from assumptions.
Use a small, targeted experiment when it can resolve an important uncertainty.

5. Keep public interfaces simple for common use cases.
Add code and tests when they protect important behavior or realistic failure modes, rather than
chasing theoretical completeness.

6. Use red-green-refactor development for bug fixes and behavior changes.
Before starting, run the relevant existing tests to establish a baseline.
Write a focused test for the intended behavior and run it against the unchanged code, checking
that it fails for the expected reason (red).
Apply the fix and rerun the new test and relevant existing tests to confirm they pass (green).
Refactor where it improves clarity or maintainability, keeping the tests passing.
If the baseline already fails or a regression test is impractical, report why and how the change
will be verified.

### GitLab context

You may access GitLab without asking to read relevant open merge requests (MRs), issues, and
discussions in both.
Consult them when they can clarify requirements, related work, or earlier decisions, and account
for information already discussed.
Posting comments or changing GitLab state requires an explicit request.

### Subagents

You may spawn subagents without asking for bounded implementation tasks or independent review,
using the smallest model and reasoning effort that can do the task well.
Check their findings, apply useful feedback, and repeat implementation and review when unresolved
issues warrant it.
Keep final judgment with the lead agent and stop when the relevant checks pass and substantive
concerns are resolved.

### Verification

Run the relevant existing tests and inspect the actual result before calling the work done.
For a refactor, verify that the existing behavior is preserved unless a behavior change was
agreed.
Comments explain non-obvious constraints, conventions, units, or numerical caveats.
Keep extended rationale in the commit message or the merge request description.
Run CPU-intensive checks at low priority, for example with `nice -n 10`.

## What is calorine

calorine is a Python package for constructing and sampling Neuroevolution Potential (NEP)
machine-learning interatomic potential models via the [GPUMD](https://gpumd.org/) package.
It provides:

- ASE calculators for NEP models (CPU and GPU)
- File I/O for GPUMD formats
- Tools for phonons, elastic properties, thermodynamics, entropy, and IR/Raman/dielectric-function
  spectra
- Training setup utilities for NEP models

## Commands

### Build and install

```bash
# Rebuild the C++ extension in place (use this, not pip install -e .)
python setup.py build_ext --inplace
```

A C++17 compiler is required and `setup.py` enforces the standard, and pybind11 must be available.

`src/nepy/nepy.cpp` includes the other sources of `src/nepy/` instead of having them compiled
separately, so setuptools sees one source file.
The extension lists the rest as dependencies, so an edit to any of them triggers a rebuild.
Rebuild after switching branches, since the compiled `.so` is a build artifact that a checkout
leaves alone while `src/nepy/` changes underneath it.

An extension built against a newer libstdc++ than the environment it runs in fails to import at
all, with `ImportError: ... version GLIBCXX_... not found`.
Rebuild in the environment you run in.
Preloading the older library (`LD_PRELOAD=/usr/lib/x86_64-linux-gnu/libstdc++.so.6`) makes the old
binary import long enough to rebuild.

### Tests

```bash
# Run all tests with coverage
coverage run -m pytest --verbose tests/
coverage report -m

# Run everything that works without a GPU
pytest -m 'not gpumd' tests/

# Run the docstring examples
xdoctest calorine

# Run a single test file
pytest tests/test_cpunep.py -v

# Run a single test
pytest tests/test_cpunep.py::test_function_name -v
```

Run pytest from the project root, since the suite resolves fixture paths such as
`tests/nep_models/` relative to the working directory.

Tests that drive the `gpumd` or `nep` executable carry the `gpumd` marker, registered in
`pyproject.toml`, and fail rather than skip when the executable is missing.
Point `CALORINE_GPUMD_COMMAND` and `CALORINE_NEP_COMMAND` at a GPUMD build to run them.
Those tests need a GPU as well.
`pytest -m 'not gpumd'` deselects them, which is what the python version matrix in
`.gitlab-ci.yml` runs.
With neither binary available the suite reports 85 failed and 1830 passed, while
`pytest -m 'not gpumd'` deselects 86 and reports 1829 passed (12 December 2026).
A new test that drives either executable has to carry the marker, since nothing checks for a
missing one.

`addopts = "--strict-markers"` in `pyproject.toml` turns a mistyped marker into an error rather
than a warning.

`tests/warning_utils.py` holds `get_warning_messages`, which selects the warnings of one category
out of a `pytest.warns` record.
Use it instead of counting or indexing the raw record, which couples a test to whatever the
dependencies happen to warn about and breaks on an unrelated upgrade.

A docstring example that cannot run as written, because it needs a model file or a populated
directory, carries a `>>> # xdoctest: +SKIP` line, and one that would write a file into the
working directory carries the directive as a trailing comment.
`doc/conf.py` removes both forms before rendering, so the published example reads as the reader
would type it.

### Style and lint

```bash
flake8 calorine/ tests/ doc/
```

### Documentation

```bash
sphinx-build -W doc/ public/
```

## Code style

- Python 3.10 is the minimum version, so write `X | None` rather than `Optional[X]`, `list[str]`
  rather than `List[str]`, and take `Iterable` from `collections.abc`
- PEP8, max line length **100**, flake8-enforced (see `.flake8`)
- Single quotes for strings, triple double-quotes for docstrings
- **NumPy-style docstrings** required for all public functions and classes (see `CONTRIBUTING.md`)
- A public docstring says what the caller needs in order to use the interface correctly,
  including units and conventions
- Commit message prefixes: `BLD`, `BUG`, `DOC`, `ENH`, `MAINT`, `STY`, `TST`
- **American English** throughout (code, comments, docstrings, documentation)
- Expressive, full names for functions and variables (`get_number_of_structures`, not
  `get_nbr_struct`)
- New features come with documentation and tests
- Delete code that is no longer used instead of committing it commented out

## Writing style

These rules cover all prose in the repository: documentation, docstrings, comments, commit
messages, merge request descriptions, and the markdown cells of the tutorial notebooks.

- Write one sentence per line, so that a diff shows which sentence changed.
- Write short sentences.
  Split a long one instead of joining clauses with commas.
- Say a thing once, and cut a sentence that repeats an earlier one.
- Describe the current state.
  Do not write what a setting, a value, or a file previously was, and do not contrast with an
  earlier release or an earlier version of the code, since git history already records it.
  Explain a constraint by naming its cause, which is durable, instead of narrating the change
  that revealed it.
- Do not write what a thing is not, unless the negation carries information the reader needs.
  State the mechanism positively.
- Avoid long dashes (em dashes) and semicolons unless there is a strong reason to use one.
- Avoid jargon and metaphor.
  Name the concrete thing, for example "hiding them behind a compilation flag" rather than
  "gating" them.
- Keep docstrings compact.
  Say what a parameter or a return value is, and stop.
  Let the annotations carry the type, give a shape only where the caller cannot infer it, and
  give units a clause where they are not obvious.

### Unicode

Write operators and arrows in ASCII: `->` instead of an arrow character, `*` instead of a
multiplication sign, `a1` instead of a subscripted index.
Keep letters and physical symbols literal: `Å`, `Δ`, `μ`.

Keep literal Unicode characters as-is in file contents rather than escaping them to `\uXXXX`
sequences.
When writing JSON, notebooks included, pass `ensure_ascii=False` to `json.dump`/`json.dumps`,
since the default escapes every non-ASCII character.

## Notebooks and tutorials

- Write to the intended file directly.
  Do not use `tempfile` or a temporary directory in a tutorial, since the reader runs the same
  commands and keeps the output.
- A tutorial stands on its own.
  Do not refer to another notebook for context.
- Keep large data files out of the repository.
  The input files of the tutorials are published as versions of one Zenodo record, concept DOI
  `10.5281/zenodo.10658777`, and a notebook downloads what it needs from the current version.
  Point every notebook at the same version.
- Use raw strings where a literal backslash would otherwise have to be escaped.
- The notebooks under `tutorials/` are symlinked into `doc/get_started/` and run in CI under
  `pytest --nbmake`, so a notebook has to execute from top to bottom on a GPU runner.

## Merge request descriptions

When asked for an MR description: keep it brief and render it as a markdown code block so it can
be copied directly.

## Release notes

Release notes are a flat bullet list with no section headers. Order: new features first, bug
fixes after, maintenance/CI/docs last. Each item ends with the MR number(s) it covers.

Format:
```
* short description of change !NNN
* another change !NNN !NNN
```

Style rules:
- Backtick-quote file names, function names, and CLI options (e.g. `` `read_structures` ``,
  `` `nep.txt` ``)
- Keep each item to one line
- Render the full list as a markdown code block so it can be copied directly

To find MR numbers, run
`git log <prev_tag>..HEAD --format="%s%n%b" | grep "See merge request"` and match each number to
its commit subject from the same log.
Verify against previous releases at
`https://gitlab.com/api/v4/projects/materials-modeling%2Fcalorine/releases`.

## Architecture

### Package layout

```
calorine/
  calculators/   # ASE Calculator subclasses: CPUNEP (pybind11 C++) and GPUNEP (calls the GPUMD executable)
  env.py         # Runtime configuration via CALORINE_* environment variables
  nep/           # NEP model I/O, descriptor/force evaluation, training setup, tensor-convention helpers
  gpumd/         # Read/write GPUMD input/output files (XYZ, run files, thermo, HAC, etc.)
  tools/         # Higher-level analysis: phonons, elastic stiffness, entropy, structure utils,
                 # IR/Raman spectra, dielectric function, refractive index, batch NEP prediction

src/nepy/        # C++ source for the CPU NEP implementation, wrapped via pybind11 into _nepy
tests/           # pytest suite, test models in tests/nep_models/, example files in tests/example_files/
tutorials/       # Jupyter notebooks, symlinked into doc/get_started/ for the Sphinx build
doc/             # Sphinx docs
```

MACE model I/O utilities live on the branch `origin/feat/basic-support-for-mace` only.

### Dependencies

ase, numpy, pandas, scikit-learn and scipy are required.
The `additional_features` extra carries phonopy and spglib, used by the phonon and structure
tools, and torch and tqdm, used by `calorine.tools.entropy`.
`entropy.py` substitutes placeholder objects for a missing torch, so importing `calorine.tools`
works without it, and `get_entropy` then computes with NumPy on the CPU.

### Calculators

- **CPUNEP** (`calorine/calculators/cpunep.py`) uses the `_nepy` C++ extension (built from
  `src/nepy/nepy.cpp`) to evaluate NEP models on the CPU without GPUMD.
- `CPUNEP._sync_nepy` keeps the backend in step with the attached structure, comparing `atoms`
  against `_nepy_atoms`, a snapshot of what the backend last saw.
  Deriving the changes there rather than from the `system_changes` argument of `calculate` also
  covers the gradient methods, which take no structure argument, and a structure modified in place.
  Masses are compared separately, since ASE does not track them and `NEPY` uses them for the
  center of mass correction of the dipole gradient.
  A `NEPY` object is bound to a fixed number of atoms, its setters writing into buffers they
  cannot resize, so a change in the number of atoms rebuilds it.
  A setter that raises, for example on an invalid cell, may leave part of the update in `NEPY`.
  `_sync_nepy` then clears `_nepy_atoms`, and the next sync rebuilds `NEPY`.
  Every sync that changes something clears `self.results`.
  `pbc` is part of the comparison, and `_update_pbc` passes it to `NEPY.set_pbc`.
  `_setup_nepy` in `calorine/nep/nep.py` passes it as well.
  For a temperature model it also compares the temperature, the `temperature` parameter taking
  precedence over `atoms.info['temperature']`, against `_nepy_temperature`.
  `CPUNEP.check_state` and `GPUNEP.check_state` report a change of `atoms.info['temperature']`,
  which ASE does not compare, through `_temperature_system_changes` in `calorine/nep/nep.py`.
  `CPUNEP.set` clears the results when the `temperature` parameter changes.
- **GPUNEP** (`calorine/calculators/gpunep.py`) shells out to the `gpumd` binary, writing input
  files and parsing outputs.
  gpumd reads `nep.txt` in format 1 only, so `_write_potential` writes a legacy model in format 1
  to `nep_format_1.txt` in the run directory and names that file in `run.in`.
  `GPUNEP.__init__` builds the lines in format 1 through `Model._format_1_lines`, which
  `Model.write` uses as well, and refuses a legacy model that format 1 cannot hold before it
  warns of the conversion.
  `_write_potential` writes those lines before each run, and refuses a legacy model that is
  `nep_format_1.txt` in the run directory.
  A model in format 1 at that name is passed on as it is.
  A model file that the caller names in the parameters of `run_custom_md` is passed on as it is.
  A single-point calculation runs one `dump_xyz` that writes positions and forces to `movie.xyz`
  and reads the last frame back, with `precision double` because the default output carries fewer
  digits than the forces do.
  The energy and the stress come from `energy=` and `virial=` on the comment line of that frame.
  The `stress=` field there is the pressure tensor, of opposite sign and with the kinetic
  contribution, so the stress is `-virial / V`.
  A charge model adds a second `dump_xyz`, writing `charge` and `bec` to `charges_and_bec.xyz`.
  Without a directory, `_run_directory` runs each calculation in a new temporary directory and
  removes it afterwards, also after an exception, and `directory` is None outside a calculation.
  `_use_temporary_directory` is derived from `_directory`, so a directory assigned after
  construction is used and kept.
  `_output_path` and `execute` raise `FileNotFoundError` while `directory` is None.
- All calculators use ASE `Atoms` objects as the primary structure representation.

### Environment variables

`calorine.env.calorine_getenv(name)` looks up the `CALORINE_<name>` environment variable against a
hardcoded `defaults` dict in `calorine/env.py`, raising `ValueError` for an unrecognized name.
`GPUNEP` uses it to resolve `CALORINE_GPUMD_COMMAND` (default `'gpumd'`), and
`calorine.tools.batch_predict_properties` uses it to resolve `CALORINE_NEP_COMMAND` (default
`'nep'`) when no explicit `command` argument is passed.
New environment variables belong in that `defaults` dict.
`calorine.nep.nep.get_dipole_gradient`, `_dipole_gradient_nep` and `_predict_dipole_batch` follow
the same pattern: `nep_command` defaults to `None` and is resolved at call time, so an explicit
argument always takes precedence over the environment variable.

### The NEP model

The `calorine.nep` module handles the NEP model file format (NEP4, QNEP and TNEP) and provides
`get_descriptors()` and `get_potential_forces_and_virials()`.
NEP4 is the only version calorine reads, enforced by `_require_nep4`.

calorine reads `nep.txt` and `nep.restart` in format 1 of GPUMD, described in
`potentials/nep/nep_model_format.md` of GPUMD, and in the legacy format.
`_is_format_1` tells them apart by the first token, `nep` in format 1 and a token such as
`nep4_zbl` in the legacy format.
`_FORMAT_1_MODELS` maps the field `model` of format 1, and `_LEGACY_MODELS` the first token of
the legacy format, to the model type, the charge mode and the van der Waals flag of `Model`.
`_LEGACY_MODELS` also records whether a `zbl` line follows.
It holds the tokens that `NEP::init_from_file` accepts and the temperature tokens that gpumd
reads, and `read_model` refuses any other token.
It also holds `nep4_charge_vdw` and `nep4_zbl_charge_vdw`, the tokens of a combined charge and
van der Waals model, which neither of them reads.
`read_model` reads such a model, and `_check_model_is_supported` refuses it in `CPUNEP` and
`_setup_nepy`.
A token added to `nep.cpp` belongs in that table as well.
`_get_format_1_contents` returns the header dict of the legacy reader, with the model type taken
from the `model` field, and the values of the blocks `parameters`, `q_scaler` and
`zbl_parameters` in this order.
The block `parameters` holds the descriptor parameters in the order of format 1.
The reader of format 1 follows `NEP_File::read` and `NEP_Model_File` of GPUMD (`src/utilities/nep_file.cu`, `nep_model_file.cu`).
It takes the first token and the species in any case, returns the species as the symbols of the elements from H to Pu, and accepts a comment on the first line.
`_parse_double` reads a number as `NEP_File::parse_double` does, a finite decimal number that does not round to zero unless it is zero.
`_is_float_value` adds the range of single precision, compared in double precision as `to_float` of GPUMD compares it.
`_is_block_value` applies both to a single value.
`_get_block_values` checks the values of a block together with NumPy and calls
`_is_block_value` one value at a time only for a value that rounds to zero and to report
the first value that fails.
`_get_format_1_header`, which `_get_nep_header` and `_require_one_hidden_layer` call, reads
the first line and the fields up to the first block, and reads the whole file only when
`model` or `ann` is not among them.
It leaves the values to the reader that follows, which is the C++ reader in `_setup_nepy`.
`_read_format_1_fields` reads the fields with the counts and the ranges of `NEP_Model_File`, the floats through both checks and the energy references through `_parse_double`.
The angular `n_max` reaches 14, which a model of 135 angular descriptor components needs, and the angular `basis_size` 16.
`ann` takes up to 300 neurons and a second value of 0, as `NEP_Model_File` does.
`_check_format_1_zbl` compares the ZBL cutoffs after the conversion to single precision, as GPUMD does.
A block `zbl_parameters` is rejected unless the model uses flexible ZBL, since GPUMD reports it as an unhandled block.
A restart in format 1 is read as tokens, as `read_nep_restart_file` of GPUMD reads it, with non-negative standard deviations.
Format 1 stores the descriptor parameters with the pair of species first, which
`_sort_descriptor_parameters(..., pair_major=True)` reads.
`Model.energy_reference` holds the reference energy of each species, which format 1 holds for
every model with an energy and GPUMD adds to the energy of each atom.
A legacy file is read with references of zero, and a dipole or polarizability model has `None`.
A restart in format 1 holds the energy references as well, and `read_restart` rejects one whose
references differ from those of the model.
`Model.write` and `Model.write_restart` write format 1 with the fields and records in the order of
`write_nep_header` and `write_nep_restart` in `src/main_nep/common/nep_io.cu` of GPUMD.
`Model._format_1_model_name` gives the field `model` from the inverse of `_FORMAT_1_MODELS`,
and refuses a model type, charge mode and van der Waals flag that name no model.
`_descriptor_parameter_values` gives the descriptor parameters with the pair of species first.
Format 1 rejects typewise cutoffs for `qnep1` and `qnep2`, and so does `Model.write`.
`Model.write` builds the lines in memory and parses them with `_get_format_1_contents`,
and `Model._restart_lines` parses its lines with `_get_format_1_restart_contents`, so a
file that calorine or GPUMD would not read back is refused before any file is opened.
`Model._energy_reference_values` raises unless `energy_reference` is `None` or holds
exactly the species of the model.
`tests/nep_models/format_1/` holds the models of `tests/nep_models/` converted with
`potentials/nep/nep_model_converter.py` of GPUMD, and `nep_PbTe_energy_reference` and
`qnep_PbTe_energy_reference`, the models and restarts of `examples/nep_train/` and
`examples/qnep_train/` of GPUMD at commit `8be67ece`, whose references GPUMD fitted.

`Model.model_type` is one of `potential`, `potential_with_charges`, `dipole`, `polarizability` and
`temperature`.
A temperature model (`model nep_temperature` in format 1, `nep4_temperature` or
`nep4_zbl_temperature` in the legacy format, `model nep_temperature` in `nep.in`) appends the temperature to the descriptor as the last network input.
`q_scaler` therefore has one entry more than the descriptor, and `nep` writes it as 0.001.
`_number_of_network_inputs` returns that input dimension.

A model has one hidden layer, as GPUMD supports.
The second value of the `ANN` line of `nep.txt` is 0, and `Model.write` writes it as 0.
`_require_no_second_hidden_layer` refuses any other value, which `read_model` reads from a legacy
file, and `_read_format_1_fields` and `_get_format_1_header` refuse it in format 1.
`_require_one_hidden_layer` applies the same check to the header alone.
`_setup_nepy`, `CPUNEP.__init__` and `GPUNEP.__init__` call it, since the `_nepy` extension raises
a `RuntimeError` on such a legacy file, naming the line instead of the architecture.

A temperature model (cgNEP) takes the temperature as the last input of the network.
`src/nepy` adds it to `annmb.dim` and sets `q[dim - 1]` from `ParaMB.temperature`, as
`src/force/nep.cu` does, and `NEPY.get_descriptors` leaves it out.
The format 1 reader of `src/nepy` reads `nep_temperature` with the rules of `nep`, ZBL optional and
`energy_reference` required, as `NEP_Model_File::parse` of GPUMD does.
`_resolve_temperature` in `calorine/nep/nep.py` lets a `temperature` argument take precedence over
`atoms.info['temperature']`, and `_require_temperature_model` refuses a temperature for any other
model.
gpumd takes the temperature input from the target temperature of the ensemble
(`main_gpumd/run.cu`), so the single point of `GPUNEP` runs a temperature model as
`nvt_ber T T 100` instead of `nve`.
`nvt_ber` refuses a temperature of 0 K, and `nve` leaves the target temperature
(`Integrate::temperature1`) uninitialized, so `GPUNEP` refuses 0 K while `CPUNEP` evaluates it.
`_kept_descriptor_columns` appends the temperature column to the kept columns of both layouts, so
`augment` and `prune` keep it last in `w0`, its restart entries and `q_scaler`.
`MAX_DIM` (150) bounds the network inputs, which leaves a temperature model 149 descriptor
components.
`MAX_DIM` and `MAX_DIM_ANGULAR` (135) are those of the `gpumd` executable of GPUMD, while its
`nep` executable reads at most 103 and 90.
`MAX_NEURON` (300) bounds the neurons of the hidden layer and sizes the array of the latent
space, as format 1 allows, while `nep` trains at most 120.

`calorine.nep.model.Model` supports architecture manipulation (`add_species`, `remove_species`,
`keep_species`, `augment`, `prune`, `reorder`, `set_restart_sigma`, `initialize_parameters`).
Each of these returns a new `Model` via `copy.deepcopy` rather than mutating in place.
`add_species`, `augment`, `prune` and `initialize_parameters` require `restart_parameters` to be
loaded already (via `read_model(..., restart_file=...)` or `model.read_restart()`), while
`remove_species` and `keep_species` work without one and prune the restart only if it is loaded.
`reorder(order)` needs no restart parameters, since it only permutes `types` and the positional
`radial_cutoff`/`angular_cutoff` lists of a typewise-cutoff model, the per-species dicts being
keyed by species name rather than by position.
It exists to align the species order of two models used jointly by GPUMD, for example a NEP
potential and a TNEP dipole or polarizability model referenced together in `run.in`.
`read_model()` and `Model.write()` also accept an optional `restart_file` argument to read or write
`nep.restart` alongside `nep.txt` in one call.

`Model.zbl_typewise_cutoff_factor` is `None` unless the `zbl` line in `nep.txt` carries an optional
third value (`use_typewise_cutoff_zbl` during training).
`read_model()` splits it off `zbl`, and `Model.write()` re-appends it to the `zbl` line only when
it is set.
There are no `radial_typewise_cutoff_factor`/`angular_typewise_cutoff_factor` counterparts, since
`nep.txt` carries no such fields.

A flexible ZBL potential is marked by `zbl 0 0` and holds a table, 10 values per pair of species in
the order 1-1, 1-2, ..., n-n, in the block `zbl_parameters` of format 1 and after `q_scaler` in
the legacy format.
`read_model()` reads it into `Model.zbl_parameters`, keyed by pair, and `Model.write()` writes it
back, with `_flexible_zbl_pairs` as the one definition of the pair order.
`_is_flexible_zbl` decides from `Model.zbl` alone whether a model is flexible, and every consumer
goes through it, so a stale `zbl_parameters` on a universal model is ignored.
`_flexible_zbl_rows` validates the table, and `Model.write` and `Model.write_nepfile` call it
before opening a file.
The table is excluded from `n_parameters`, being fixed by `zbl.in` instead of trained, and
`nep.restart` does not carry it.
`_flexible_zbl_rows` takes each pair in either order of its species, so `reorder` leaves the table
as it is, while `remove_species` drops the pairs of the removed species and `add_species` refuses
such a model.
`nep` trains with the table of `zbl.in`, which `Model.write_nepfile` writes next to `nep.in`, and
predicts with the table of `nep.txt`.
GPUMD reads flexible ZBL for model `nep` only, in `nep.txt` and in `nep.in`.
`_require_flexible_zbl_model` refuses it for another model in the reader of format 1, and thus in
`Model.write`, and in `Model.write_nepfile`, and the C++ reader of format 1 refuses it as well.
A legacy file of another model with flexible ZBL is read and evaluated, and cannot be written.

`Model.charge_mode` (0, 1 or 2) records which qNEP Ewald-summation variant a
`potential_with_charges` model uses, meaning real plus reciprocal space or reciprocal space only,
and round-trips through `read_model()` and `Model.write()`.
`augment(charge_head=True, charge_mode=...)` sets it when promoting a `potential` model to
`potential_with_charges`, and requires a `potential` model and a `charge_mode` of 1 or 2.

The float-valued fields (`cutoff` and `zbl`) and the values of the blocks and of `nep.restart` go
through `_format_header_float`, which uses `%.9g` as GPUMD does, so a cutoff of 6 is written as `6`
rather than `6.0`, and falls back to full precision where `%.9g` would lose digits.
A model in double precision is thus written without loss, and a file of GPUMD is reproduced.
`test_write_reproduces_nep_txt` pins the written file against the converted copy in format 1 of
every model in `tests/nep_models/`, collected by glob so a fixture added later is covered, and
compares the numbers by value, since the converter keeps the digits of the legacy file.
`nep4_old_style_polarizability_header.txt` is excluded there, being the fixture for the
polarizability header error that `read_model` raises on purpose.
`test_write_reproduces_files_of_gpumd` pins the text of `nep.txt` and `nep.restart` against the
files that `nep` wrote.

### Restart sigma discipline

The structural methods never assign a sigma value themselves.
`augment` initializes every parameter it creates to `mu = 0` and leaves the corresponding sigma
unset (`NaN`), so the augmented model reproduces the original one and a restart continues from the
state the original model reached.
`remove_species`, `keep_species` and `prune` leave surviving parameters exactly as they were.
`add_species` is the deliberate exception: it builds an entirely new sub-network, so it draws `mu`
from `U(-1, 1)` with an optional `seed`, mimicking training from scratch.

`Model.set_restart_sigma` is the only method that assigns sigma, and `Model.write_restart` refuses
to write while any sigma is still `NaN`.
Its `component` selector accepts `'network_weights'`, `'descriptor'` and `'charge_head'`, its
`strategy` accepts `'constant'`, `'scale_mu'` (the default, `max(floor, factor*|mu|)` with factor
0.1), `'scale_sigma'`, `'uniform'` and `'normal'`, and its `target` accepts `'unset'` (the
default), `'set'` and `'all'`.
It bootstraps `restart_parameters` from the model when none is loaded, so a plain `nep.txt` can be
turned into a restart.
Freezing everything already trained is
`set_restart_sigma(strategy='constant', value=0.0, target='set')`, which has to come before filling
the unset entries, since `target='unset'` removes the distinction between old and new parameters.
`Model.initialize_parameters` writes both the model parameters and the restart `mu` and never
touches sigma, so the call order `augment` -> `initialize_parameters` -> `set_restart_sigma` is
load-bearing: an unset sigma is the marker for a new parameter.

`sqrt_epsilon_infinity` is the one parameter outside that discipline.
`augment(charge_head=True)` starts it at the value of the `sqrt_epsilon_infinity` argument (1 by
default, rejected unless positive) rather than at zero, and `initialize_parameters` skips it under
every `strategy`, `target`, `species` and `component`, so `component='charge_head'` reaches
`w1_charge` alone.
`epsilon_infinity` is the square of it, the high-frequency dielectric constant, so a value drawn
from `U(-1, 1)` is not a starting point: seed 4 gives -6.15e-4, hence an `epsilon_infinity` of
3.8e-7.
The sigma is still left unset, as for any other new parameter, and both `nep.txt` and
`nep.restart` hold the **linear** value.
`epsilon_infinity` never divides anything: its only use is `scale_bec`, which multiplies all nine
BEC components by `sqrt_eps_inf`.

### Parameter counts

`Model.n_frozen_parameters` (sigma exactly 0) and `Model.n_unset_parameters` (sigma `NaN`) return
`None` when no restart is loaded.
`Model.parameter_counts` is a per-component dict whose values are `{'total', 'frozen', 'unset'}`
with a restart loaded and `{'total'}` only without one.
A useful invariant, which holds for all 28 readable models in `tests/nep_models/`: the
`parameter_counts` totals plus `len(q_scaler)` equal `n_parameters`.

### Registering a new parameter head

A per-species head added to `ann_parameters` must be added to `_ANN_HEADS` in
`calorine/nep/model.py`, at the position in which the files store it, and to `_network_heads` with
its shape.
`_network_parameter_values`, `_restart_leaves` and `_new_restart_parameters_from_model` iterate
over `_ANN_HEADS`.
A head that belongs to a new component also needs an entry in `_RESTART_COMPONENTS` and in
`_parameter_component`, and a branch of its own in `_restart_leaves`.
There are two parallel traversals and a head has to be known to both.
`_restart_leaves` walks the restart and drives `set_restart_sigma`, the `write_restart` NaN guard,
the restart bootstrap, and the with-restart `parameter_counts`, so an unregistered head is silently
exempt from all four and gets written out as a literal `nan`.
`_model_parameter_leaves` walks the model instead, classifying each head via
`_parameter_component`, and drives `initialize_parameters` and the without-restart
`parameter_counts`.
An unregistered head there falls through to `network_weights`, so a `component=`-restricted call
reaches the wrong set of parameters without raising.
`test_restart_leaves_reaches_every_ann_parameter` in `tests/test_nep_model.py` guards the restart
traversal, and only for a model that ships a restart.
The model traversal has no guard at all.

The heads of one network are `w0`, `b0` and `w1`, plus `w1_charge` or `w1_vdw`, indexed by layer.
The output bias at the top level of `ann_parameters` is `b1`.
`_network_heads` holds the order and the shapes in which a file stores the heads.
`_sort_ann_parameters` reads them through it, and `_network_parameter_values` writes them back
for both `Model.write` and `Model.write_restart`.
`_check_network_architecture` compares the stored heads, the output bias and `q_scaler` against
`_network_heads` before either writer opens its file, so a model whose architecture fields were
changed after reading is refused instead of written.
`_number_of_network_parameters` counts the parameters of one network for `read_model` and
`_recalculate_parameter_counts`.
`test_parsed_temperature_network_reproduces_nep` in `tests/test_nep4_execution.py`
evaluates the parsed network on the descriptors that `nep` writes and compares the energies.

### Output biases

How many output biases a network pass carries comes from
`_number_of_output_biases(is_model_with_charges)` and from nowhere else.
All of `read_model`, `Model.read_restart`, `_sort_ann_parameters` and
`_recalculate_parameter_counts` call it, so the count that slices the ANN block cannot differ from
the count that parses it.
It is 2 for a charge model, `sqrt_epsilon_infinity` preceding the global bias, and 1 otherwise.
It counts the biases of **one network pass**.
The number of passes comes from `_number_of_network_passes(model_type)`, the length of
`_network_suffixes(model_type)`, which is `('', '_polar')` for a polarizability model and `('',)`
otherwise.
`read_model`, `Model.read_restart` and `_recalculate_parameter_counts` multiply the parameters of
one pass by it.
`_sort_ann_parameters`, `_check_network_architecture`, `_network_parameter_values`,
`_restart_leaves` and `_new_restart_parameters_from_model` iterate over the suffixes.
If a new model type changes the bias layout, change `_number_of_output_biases` and nothing else.

### Writing nep.in from a model

`Model.training_parameters` returns every `nep.in` keyword that describes the model, and
`Model.write_nepfile(filename, parameters=None)` writes them out, optionally merging in training
parameters read from an existing `nep.in`.
Any model keyword in `parameters` is discarded in favor of the value of the model, with a warning
naming both, and a keyword that does not apply to the model at all is removed rather than carried
over, such as a `zbl` line for a model without ZBL repulsion.
Note the asymmetry with the module-level `write_nepfile(parameters, dirname)`, which takes a
*directory*: the method takes a *file name*, as `Model.write` and `Model.write_restart` do.

The keyword set is not free to drift.
It must match what `compare_with_nep_txt` (`src/main_nep/common/nep_io.cu` in GPUMD)
checks a supplied `nep.in` against, since `nep` refuses to run on a disagreement.
`test_training_parameters_covers_every_checked_keyword` pins the exact set per model kind, so a
keyword that stops being written, or starts being written for the wrong kind of model, fails there
rather than in a training run.
Insertion order is part of the contract too: `type` must precede `cutoff`, which `nep` sizes by the
number of types.
`training_parameters` selects the model through `model`, with the name that
`Model._format_1_model_name` gives.
`nep` rejects the other keywords that select a model, `_MODEL_SELECTION_KEYWORDS`, and
`write_nepfile` replaces a supplied one by `model` with a warning.
`flip_charge`, on a line of its own or following the mode on a `charge_mode` line, configures
the training run and is written as `flip_charge` for a model with charges.
`nep` refuses it for any other model, and `write_nepfile` drops it there with a warning.
`write_nepfile` refuses a value other than 0 or 1, and two values that disagree.
`use_typewise_cutoff_zbl` may appear bare, which requests the default factor of 0.7.
A supplied `l_max` line is compared as `nep` reads it, as C integers padded with the defaults of
`nep` and with the four-body flag as a truth value.
A field that `nep` rejects, such as `4.0`, is reported with a warning.
`l_max 4 1 0` agrees with a model whose `l_max` is `[4, 2]`.
A flexible ZBL potential (`zbl 0 0` in `nep.txt`) needs a `zbl.in` file next to `nep.in`, which
`Model.write_nepfile` writes.
Its `zbl` keyword only enables ZBL, and `training_parameters` emits 2 Å, since `nep` requires a
value from 1 to 4 Å and takes the cutoffs from `zbl.in`.
A pair of ZBL cutoffs whose inner value is not half the outer one cannot be expressed in `nep.in`
and is reported with a warning.

### Batch prediction and run directories

`calorine.tools.batch_predict_properties` (`calorine/tools/prediction.py`) evaluates a NEP model for
a list of structures in one pass by driving the `prediction` mode of the `nep` executable.
It writes `nep.in`, `nep.txt` and `train.xyz` to a temporary or given directory, plus `zbl.in`
for a flexible ZBL model, runs `nep`, and parses the result via `calorine.nep.io.read_structures`.
This is substantially faster than evaluating structures one at a time with `CPUNEP` or `GPUNEP`,
since all structures transfer to the GPU in a single pass.
A temperature model evaluates each structure at its `info['temperature']`, which `write_structures`
writes to `train.xyz` as `temperature=` and which `nep` requires of every frame.
`batch_predict_properties` and `setup_training` with `model nep_temperature` refuse a structure
without one.
It writes `nep.in` and `zbl.in` through `Model.write_nepfile`, which takes the whole `nep.in`
keyword set from `Model.training_parameters`, so that derivation stays in one place.

Reusing a run directory warns on the files of an earlier run, naming them, not on a non-empty
directory.
`GPUNEP.run_custom_md` and `batch_predict_properties` each hold their own `_PREVIOUS_RUN_FILES`
tuple and `_find_previous_run_files` helper, since the two executables leave different files
behind, listing the input and output files plus anything ending in `.out`.
For `GPUNEP` the `nep.txt` the model is loaded from and the converted copy `nep_format_1.txt`
are not flagged, and its `stderr` file is left out because the shell creates it on every run.
`batch_predict_properties` writes the model it reads to `nep.txt` in the run directory, also for a
model given as a file name, so it lists `nep.txt` among the files of an earlier run and refuses a
model file that is that `nep.txt`.
It removes `nep.in`, `nep.txt`, `train.xyz` and `zbl.in` from the run directory before writing
them, since writing to a symbolic or hard link of one of these names would change the file the link
points to.
`GPUNEP` removes `run.in` and `model.xyz` the same way, and `nep_format_1.txt` only when it
writes a converted model there.
It leaves the output files in place, since `gpumd` appends to them.

### Training setup

`calorine.nep.setup_training` (`calorine/nep/training_factory.py`) supports three mutually
exclusive `mode`s.
`'kfold'` and `'bagging'` split a single `structures` list, writing `nepmodel_full` and
`nepmodel_split*` directories, while `'fixed'` takes pre-defined
`train_structures`/`test_structures` directly, writes a single `nepmodel` directory, and forbids
`structures`, `n_splits`, `train_fraction` and `enforced_structures` from also being set.
`setup_fine_tuning_nep89` validates `parameters` against a blacklist (`nep89_parameters`, the keys
NEP89 fine-tuning fixes) rather than a whitelist, so any parameter not among the fixed defaults of
NEP89 is allowed through.

### GPUMD file I/O

`calorine.gpumd.io` contains readers and writers for the GPUMD file formats (`read_xyz`,
`write_xyz`, `read_runfile`, `write_runfile`, `read_thermo`, `read_hac`, `read_kappa`, `read_msd`,
`read_sdc`, `read_shc`, `read_viscosity`, `read_mcmd` and more).

`calorine/gpumd/_header.py` parses the `#` comment header GPUMD writes on its output files, and
every reader that understands one goes through it.
GPUMD opens these files in append mode and writes one header per `run`, so a file can hold several
blocks, each with its own `dt_output` and `num_atoms`.
`read_thermo` lays the blocks end to end, giving a `time_ps` column that runs across the whole
file and normalizing each block by its own atom count.
`read_msd`, `read_sdc`, `read_viscosity` and `read_shc` refuse to combine them instead, their
output being one correlation function per run.
The normalization of `read_thermo` divides the derived `volume` and the columns named in
`_THERMO_NORMALIZABLE_COLUMNS`.
Column names are the labels of the `columns` line as written, with no translation.
The column-count layouts (9, 12, 15 or 18 for `thermo.out`) are only a fallback, for a file
written without a header, and use the GPUMD label of the column at each position.
A time column of a header reader keeps the unit of its label: `time_ps` in ps and `time_fs` in
fs, the latter being the column of `read_dpdt`.
`read_hac` reads a file without header and names its time column `time`.
`read_thermo`, `read_dipole` and `read_polarizability` add a `time_ps` column built from
`dt_output`.
`calorine.tools.spectra` takes the time step from either column.
Each block takes the names of its own `columns` line, and a column absent from a block is NaN in
the rows of that block.
The columns of the data frame are the union of those of the blocks, in the order of first
appearance.
A block without rows, left by a run stopped before its first output, takes no part in the column
names of the header.
It still counts as a block for `_require_single_block`.

`read_xyz` wraps the ASE reader because ASE mishandles the velocities, which have to be converted
from GPUMD units (Å/fs) to ASE units.
`read_runfile` casts the value of `time_step`, `velocity`, `dump_thermo`, `dump_restart` and `run`
to a number, and for `dump_xyz` casts only the leading dump interval, keeping the file name and any
flags such as `precision double force` as strings.
GPUMD no longer has a `dump_position` keyword, so `read_runfile` does not handle one.

`calorine.tools.spectra` (IR, Raman, dielectric function) and `calorine.tools.kramers_kronig`
operate on GPUMD time-series output (`dpdt.out`, `dipole.out`, `polarizability.out`, read via
`calorine.gpumd.io.read_dpdt`, `read_dipole` and `read_polarizability`) as pandas DataFrames rather
than as ASE `Atoms` objects, unlike the phonon and elastic tools.
`calorine.tools.refractive_index` works from the dielectric function those produce.

### C++ extension

The `_nepy` module is a pybind11 extension compiled from `src/nepy/nepy.cpp`, and it has to be
rebuilt whenever the C++ source changes (see "Build and install" above).

The backend reports an error by throwing an exception, which pybind11 raises in Python:
`std::runtime_error` as `RuntimeError` and `std::invalid_argument` as `ValueError`.
Nothing in `src/nepy/` calls `exit`.
An `exit` call ends the Python interpreter without a message, since `CPUNEP` and `_setup_nepy`
send the output of the backend to a temporary file or to `os.devnull`.

The neighbor lists of `neighbor_nep.cpp` follow `NEP::pbc`, as `get_expanded_box` of GPUMD does.
A direction that is not periodic has one image and no minimum image convention.
The cell list places an atom outside the cell along such a direction in the first or the last bin.
The cell vector along such a direction may be zero, and `get_cell(complete=True)` completes it.
`CPUNEP` then leaves out `stress` and `stresses`, which need the volume.
`_require_cell_vectors_along_periodic_directions` refuses a zero cell vector along a periodic
direction, which the completion would turn into images 1 Å apart.
The Ewald sum of a qNEP model and the dispersion sum of a van der Waals model run over the images
in all three directions.
`NEP::compute` refuses either model unless all three directions are periodic, as gpumd refuses a
qNEP model.

`NEP::init_from_file` reads `nep.txt` in format 1 and in the legacy format.
For format 1, `read_format_1_records` collects the fields and the blocks first, and
`get_header_line` returns the line of a field by its name, which the legacy branch reads in
order instead, so that both formats go through the same checks of the header values.
The descriptor parameters of format 1 are reordered into the layout of the legacy format, with the
pair of types last, which the evaluation indexes.
For format 1 the C++ reader applies the same rules to the first line, the elements, the cutoffs of `qnep1` and `qnep2` and the ZBL cutoffs, and `NEPY` maps the atoms to the types through `NEP::element_list`, which holds the normalized symbols.
It rejects a value of a block outside the range of single precision and a block `zbl_parameters` without flexible ZBL.
`check_format_1_fields` reads the fields of format 1 with the counts, the ranges and the precision of `NEP_Model_File`, as `_read_format_1_fields` does, before the parsing that format 1 shares with the legacy format.
`_setup_nepy` relies on it, since `_get_format_1_header` does not read the values.
A comment on the first line is accepted in format 1 only, as in `read_model`.
`NEP::energy_reference` holds the reference energy of each type, zero for a legacy file, and both
`NEP::compute` methods start the energy of each atom from it.
`compute_for_lammps` does not add it.
`NEP::init_from_file` checks each header value against the fixed-size arrays it sizes
(`NUM_ELEMENTS`, `MAX_NUM_N`, `MAX_DIM`, `MAX_DIM_ANGULAR`, `MAX_NEURON`, `NUM_OF_ABC` and
`zbl.para`), since a larger value overruns them without an error.
A new fixed-size array sized by a header value needs a check there as well.
The radial cutoff is limited to 100 Å, the limit GPUMD sets in training, since a cutoff of a few
thousand Å overflows the `int` neighbor count.
`NEPY` refuses a position that is not finite, a cell without a finite, positive volume and a cell
with a face of infinite area, in the constructor and in its setters, and
`find_neighbor_list` refuses a cell so thin that the search over periodic images could count more
neighbors of one atom than an `int` holds.
`get_expanded_box` refuses the cells for which this holds for a single atom, before it converts
the number of images to an `int`.
It also refuses a cell whose thickness along any direction, periodic or not, is below 1e-6 times
its longest vector, since the positions lose about that ratio in relative precision through the
inverse of the cell.
The search over periodic images and both Ewald sums move the atoms into the cell along the
periodic directions through `wrap_positions` first, since an image vector or the phase `k * r` is lost to rounding next to a
coordinate many cell lengths away.
Numbers are read in the classic locale, independent of the locale that a library such as
matplotlib may set for the process.

### Testing models

`tests/nep_models/` contains real NEP model files for the NEP4, QNEP and TNEP variants used by the
calculator and NEP module tests.
The charge-model files are `nep_cm0.txt` (standard NEP4), `nep_cm1.txt` (`nep4_charge1`),
`nep_cm2.txt` (`nep4_charge2`) and `qnep_BTO.txt` (also `nep4_charge1`).
`nep4_charge_vdw_BaTiO.txt` and `nep4_zbl_charge_vdw_BaTiO.txt` are the combined charge and van der
Waals models that `_write_charge_vdw_model` in `tests/test_nep_model.py` builds from `nep_cm2.txt`.
Their copies in `format_1/` were written by `nep_model_converter.py` of GPUMD.
`nep4_old_style_polarizability_header.txt` is the fixture for a header `read_model` rejects, and is
the only unreadable one.

`nep4_PbTe.txt` ships restart data, in `nep4_PbTe.restart`.
Since `add_species`, `augment`, `prune` and `initialize_parameters` all require
`restart_parameters`, it is the only model the tests of the structural methods can use.

The `*_AuCu` fixtures are temperature models (`nep4_temperature_AuCu`, `nep4_zbl_temperature_AuCu`).
Each comes with the `.restart` and the `.in` file of its training run, 100 generations of the `nep`
executable of GPUMD on eight rattled four-atom Au-Cu cells with EMT energies, forces and stresses,
and a `temperature=` value.
The files were generated with GPUMD at commit `2c93346f`.
`tests/nep_models/generate.py` regenerates them with the `nep` executable named by
`CALORINE_NEP_COMMAND`.

`tests/example_files/` contains example input and output files used by tests, including `nep/` (NEP
training outputs) and `qnep/` (qNEP training outputs with `charge_test.out` and `bec_test.out`).

### read_structures and charge models

`calorine.nep.read_structures` (in `calorine/nep/io.py`) reads NEP training output.
Valid charge modes are 0, 1 and 2 (qNEP), enforced by a `charge_mode not in [0, 1, 2]` check.
Modes 1 and 2 cause `charge_*.out` and `bec_*.out` to be parsed (condition `charge_mode in [1, 2]`).

`read_nepfile` (also in `calorine/nep/io.py`) parses `n_max`, `l_max`, `basis_size` and
`charge_mode` from `nep.in` as **lists of ints** rather than scalars, since `charge_mode` may carry
an optional second `flip_charge` value (`charge_mode <mode> [flip_charge]`).
`_get_model_type_and_charge_mode` takes the model type and the charge mode from `model` through
`_FORMAT_1_MODELS`, and from `model_type` and `charge_mode` in a `nep.in` without `model`, which
older training runs left.

**BEC NaN handling:** GPUMD writes zeros for both the predicted and the target columns in
`bec_*.out` when a structure has no BEC target data.
`read_structures` detects this by checking whether the associated xyz file contains a `'bec'` array
(`'bec' not in s.arrays`).
When it is absent, both `bec_target` and `bec_predicted` in `s.arrays` are replaced with `np.nan`
arrays of shape `(nat, 9)`, which lets callers filter structures without BEC targets via
`np.isnan`.

**In tests**, set the BEC signal with `structure.arrays['bec'] = becs` rather than
`structure.new_array('bec', becs)`, which raises `RuntimeError` when the key already exists and so
breaks a setup function called twice on the same structure.

### read_structures and per-atom properties

When `nep.in` for a TNEP model sets `atomic_v 1`, the dipole and polarizability target and
predicted values are per-atom rather than per-structure.
`read_structures` moves them from `structure.info` into `structure.arrays` as `atomic_v_target` and
`atomic_v_predicted`, reading them from the same `dipole_*.out`/`polarizability_*.out` files used
for the per-structure case and deleting the original `dipole`/`polarizability` keys.
`get_parity_data` branches on `global_properties` against `per_atom_properties` to know whether to
read from `.info` or from `.arrays`.

The `norm` selection of `get_parity_data` for `atomic_v` branches on shape.
A 3-component per-atom dipole uses a plain Euclidean norm, while a 6-component per-atom
polarizability (reduced-Voigt form) is expanded to a full 3x3 tensor via
`voigt_6_to_full_3x3_stress` before taking the Frobenius norm.
Norming the reduced-6 array directly would misweight the off-diagonal terms.

### Tensor component ordering (Voigt conventions)

`calorine/nep/tensor_conventions.py` is the single source of truth for rank-2-tensor component
ordering, used by `calculators/cpunep.py`, `nep/io.py`, `nep/nep.py` and `tools/prediction.py`.
Three conventions coexist and must not be conflated:

- `ASE_VOIGT6_ORDER` (`xx,yy,zz,yz,xz,xy`): the convention used by ASE itself.
  The public API of calorine (`atoms.get_stress()`, `get_parity_data`,
  `batch_predict_properties`) always exposes rank-2 tensors in this order.
- `NEP_REDUCED6_ORDER` (`xx,yy,zz,xy,yz,xz`): the native order of the
  `virial_*.out`/`stress_*.out`/`polarizability_*.out` files produced by the standalone `nep`
  executable, and of the per-atom virial and `get_polarizability()` output produced by `src/nepy`.
- `BEC_FULL9_ORDER`: raw, row-major, unreduced full-3x3 (`xx,xy,xz,yx,yy,yz,zx,zy,zz`).
  BEC is not symmetric, so it has no reduced-6 form.
  It is used as-is by `src/nepy`, by `nep_charge.cu` in GPUMD, and by `dump_xyz.cu`.

`reduced6_to_full_3x3`, `reduced6_permutation` and `nep_reduced6_to_ase_voigt6` convert between
these.
`calorine.nep.io.read_structures` converts virial, stress and polarizability columns from
`NEP_REDUCED6_ORDER` to `ASE_VOIGT6_ORDER` immediately on parsing, so `structure.info`,
`structure.arrays` and the default component labels of `get_parity_data` always agree.
The `thermo.out` file written by GPUMD itself is a separate case.
`dump_thermo.cu` in GPUMD writes its stress columns in ASE-Voigt order.
When adding a parser for a new GPUMD-family output file, check which convention that specific file
uses instead of assuming one of the existing helpers applies.

### Reading loss files

`calorine.nep.read_loss` takes the column names from the `# columns` header line of `loss.out`
through `_read_gpumd_header`, as written, such as `total`, `L1`, `L2` and `rmse_energy_train`.
A file without header is read by its column count, 6, 10 or 14, under the GPUMD labels.
A file with 6 columns names its RMSE columns `rmse_tensor_train` and `rmse_tensor_test`, since
the column count cannot tell a dipole model from a polarizability model.
The index is the generation column.
A restart is recognized by a generation that does not exceed the one before it, and the run it
starts is offset by the last generation of the run before it.
`nep` counts from the start again after a restart, while neppo writes a header at each call of
`Trainer.train` and continues the count, which `read_loss` keeps.
The headers take no part in this, since a generation never decreases within one run.
Runs whose column names differ are read as the union of their columns, as for `thermo.out`.
neppo writes the coexistence columns of muNEP only in the calls to `Trainer.train` whose loss
holds the term.
`format_version` is not checked.
Check what an existing function actually does before writing a helper around a data quirk, since it
may already be immune for a reason its docstring does not state.

### ASE behavior that surprises

ASE routes the extxyz `charge` column to the calculator, so `get_charges()` works while
`get_array('charge')` raises and `get_initial_charges()` returns zeros.
Any other per-atom column lands in `arrays` normally.

ASE collapses a per-atom property of one component to shape `(N,)` rather than `(N, 1)`, so reshape
explicitly wherever the width is set by the data.

### Traps when verifying against GPUMD output

`dump_xyz` appends, so reading `lines[2:2+n]` reads the oldest frame and a check can report the
output of an earlier run.
Start from a clean directory, or read the last frame.

An angular cutoff below the minimum pair separation in the training set leaves every angular
descriptor component identically zero, so the scaler divides by a zero range and every RMSE is
`nan` from the first generation.
The `nep` log shows it as "Average number of neighbors for one atom = 0".
Charge modes on the same data still report finite losses, which makes it easy to read as a defect
in plain NEP.

### Reference implementations

`~/repos/GPUMD` is the **algorithmic reference** and the ground truth for correctness.
`src/nepy/` is the **reference CPU implementation** and is ahead of the standalone NEP_CPU
repository, whose changes have not been transferred yet.
When CPU and GPU results disagree, verify CPU correctness with finite differences before concluding
GPUMD is wrong.

### Current upstream GPUMD state

Checked against GPUMD at commit `7468d6be`, 12 December 2026, which `Dockerfile` checks out.
Re-check the commit before relying on this, since it is a snapshot of a repository that moves.

- `nep.in` selects the model through `model <name>`, with the names of the field `model` of
  format 1, and rejects `model_type`, `charge_mode`, `vdw` and `charge_vdw` (`4dd81b59`).
  `flip_charge` (0 or 1) is a keyword of its own, accepted for a model with charges.
- Charge modes 1 and 2 use `NEP_Charge` (Ewald summation, `nep_charge.cu`).
- In prediction mode and with `import_q_scaler`, `nep` checks that the hyperparameters `nep.in`
  implies, defaults included, agree with the `nep.txt` supplied alongside it, and reports a
  disagreement naming the keyword (guarded by `tests_pytest/test_nep_model_consistency.py`).
  Training ignores a `nep.txt` in its directory (`8be67ece`).
- `nep` writes `nep.txt` and `nep.restart` in format 1, with `model qnep1` or `model qnep2` for a
  charge model (`8be67ece`).
  `nep` and `gpumd` read format 1 only (`ea0cc71a`).
- `model qnep3_vdw` names the combined charge and van der Waals model (`4ff49617`), which
  removes the self-energy of the charges from the reciprocal-space sum.
  `_FORMAT_1_MODELS` maps it to charge mode 2, the reciprocal-space variant.
  `CPUNEP` refuses it, and `GPUNEP` passes it to gpumd, which evaluates it through
  `NEP_Charge_VDW` (`src/force/nep_charge_vdw/`).
  `model qnep3` (`6686ed09`) is absent from `_FORMAT_1_MODELS`, and `read_model` refuses it.
- `l_max` in `nep.in` accepts up to 7 values:
  `L_max [has_q_222] [has_q_1111] [has_q_112] [has_q_123] [has_q_233] [has_q_134]`.
  The `L_max` range is 2 to 8.
  The four last flags enable additional higher-body descriptor types.
  Python I/O in calorine and the CPU extension (`src/nepy/`) support all of them.

**The `l_max` line: naming and parsing.**
The layers name the same two terms differently.
GPUMD and `src/nepy/` call the four-body and five-body terms `has_q_222` and `has_q_1111`, while
the Python `Model` calls them `l_max_4b` and `l_max_5b` and reserves the `has_q_*` names for
`has_q_112`, `has_q_123`, `has_q_233` and `has_q_134`.
In `nep.txt` the four-body field is written as `2` rather than `1` (see the `fprintf` in
`src/main_nep/fitness.cu`), so a reader must test each flag for truth instead of summing the flags
into `num_L`.
`src/nepy/nep.cpp` mirrors `read_nep_potential` in `src/force/nep.cu`.
The standalone NEP_CPU repository still sums the flags, which shortens the descriptor and produces
wrong energies and forces instead of an error.

### Continuous integration

`.gitlab-ci.yml` builds with `pip3 install --no-deps --target=$INSTDIR_LINUX .` and puts that
directory on `PYTHONPATH`, so the pipeline runs against the dependency versions baked into the
image.
Whether calorine works against the newest dependencies is answered separately by the scheduled
`fresh_install` job, which installs into a fresh venv, is allowed to fail, and prints the pytest
warnings summary so a coming incompatibility becomes visible before it turns into a failure.
The `basic_tests` job runs `xdoctest calorine` before the suite, on a GPU runner.
The documentation job runs `sphinx-build -W`, so a warning fails the build.
`pages:branch` publishes the documentation that `test_documentation` builds for a branch whose
name starts with `feat/`, `dev/` or `doc/`, or with `worktree-feat`, `worktree-dev` or
`worktree-doc` followed by `/`, `-` or nothing, at `/<slug of the branch>/` beside the main
site, as a parallel deployment of GitLab Pages.
The tutorial notebooks run under `pytest --nbmake` on a GPU runner, as a manual job.

The jobs on `$STABLE_IMAGE` run the `gpumd` and `nep` executables built into that image from
`Dockerfile`.
No job builds that image, so it is built and pushed by hand, and a change of the GPUMD checkout
in `Dockerfile` takes effect only after that.
The registry keeps one such image, which every branch uses, since the images are large.
`Dockerfile` checks out a commit of GPUMD, since no release of GPUMD reads `nep.txt` in format 1.
`scheduled:build-gpumd` builds `$SCHEDULED_IMAGE` from `Dockerfile.scheduled` with GPUMD master.

The `test:py3XX` jobs cover the python versions declared in `pyproject.toml`.
They install from source in a plain `python:$PYTHON_VERSION` image, so the C++ extension is
compiled against each interpreter, and run `pytest -m 'not gpumd'` on a runner without a GPU.
The torch CPU wheels are installed first, since the default ones depend on the nvidia CUDA
packages that these jobs never use.
`test:py310` runs on every pipeline, and the rest are manual outside a scheduled pipeline.
A python version added to the classifiers needs a job here as well.
