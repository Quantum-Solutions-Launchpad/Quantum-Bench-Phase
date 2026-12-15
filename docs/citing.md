# Citing QBP

If you use QBP in your work, please cite the paper that introduces the library:

> **QuantumBenchPhase: A quantum simulation and benchmarking library for generating phase diagrams**<br>
> Adam Godel, Adrian Acosta, Maggie Bao, Connor Howe, Shannen Espinosa, Sarah Chehade, Vardaan Sahgal, Joan Étude Arrow, and Brian J. McDermott<br>
> arXiv:2612.15933 [quant-ph] (2026)<br>
> [Abstract](https://arxiv.org/abs/2612.15933) · [PDF](https://arxiv.org/pdf/2612.15933) · [HTML](https://arxiv.org/html/2612.15933)

## About the Paper

Application-oriented quantum benchmarking increasingly centers on Hamiltonians, but a Hamiltonian alone is not a benchmark: it has to be mapped to qubits, swept across a parameter family, executed, and reduced to an observable. The paper argues that **phase diagrams** naturally organize this workflow, asking whether a method reproduces the shape of an entire parameterized family, including the boundaries where behavior changes, rather than the output of a single circuit.

The paper presents the design of QBP, where model, geometry, observable, method, backend, and error mitigation are independent parameters of one specification. It then evaluates the library across every execution mode: VQE, IQPE, and DMRG against analytic references on the [Haldane](models/haldane.md) model, noisy band-structure runs, spin structure factors that recover the phases of the [Hubbard](models/hubbard.md) model, [boundary-condition](more-examples/boundary-conditions.md) studies, [error-mitigated](more-examples/mitigation/overview.md) runs on IQM Garnet hardware, and HamLib scans over molecular hydrogen, transverse-field Ising, and 3-SAT Hamiltonians.

## BibTeX

```{code-block} bibtex
@misc{godel2026quantumbenchphase,
  title         = {{QuantumBenchPhase}: A quantum simulation and benchmarking library for generating phase diagrams},
  author        = {Godel, Adam and Acosta, Adrian and Bao, Maggie and Howe, Connor and Espinosa, Shannen and Chehade, Sarah and Sahgal, Vardaan and Arrow, Joan {\'E}tude and McDermott, Brian J.},
  year          = {2026},
  eprint        = {2612.15933},
  archivePrefix = {arXiv},
  primaryClass  = {quant-ph},
  doi           = {10.48550/arXiv.2612.15933},
  url           = {https://arxiv.org/abs/2612.15933}
}
```

## Plain Text

A. Godel, A. Acosta, M. Bao, C. Howe, S. Espinosa, S. Chehade, V. Sahgal, J. É. Arrow, and B. J. McDermott, "QuantumBenchPhase: A quantum simulation and benchmarking library for generating phase diagrams," arXiv:2612.15933 (2026).

## Related Work

QBP builds on other tools that deserve credit too. If your results use Hamiltonians ingested from [HamLib](https://quantum-journal.org/papers/q-2024-12-11-1559/), please also cite the HamLib paper, and likewise cite the backends, simulators, or hardware providers your runs depend on.
