# Experiment design

- RQ1: What do unsupervised agentic builders systematically get wrong when a spec's central demand is *usefulness* (in this case, measurement validity) rather than functionality?
- RQ2: Which configuration factors (model, reasoning effort, constraint documents, multi-agent topology, spec structuring) move design quality and in which direction?
- RQ3: Do cheap automatic proxies or LLM judge track expert judgement and reliably assess design quality of a system?

## Hypotheses

- H1: Builders produce functional benchmarks that report invalid numbers; plausibility violations are common and silent.
- H2: Domain-specific measurement constraints (e.g., Hoefler-Belli-derived) improve measurement adequacy substantially; generic "measure thoroughly" constraints do not.
- H3: Multi-agent ensembles do not beat compute-matched single agent on design quality; they increase surface area (more files, more abstraction) without improving integrity.
- H4: Reasoning effort improves measurement adequacy more than it improves engineering quality.
- H5: Conceptual integrity degrades as agent count rises.

## Evaluation protocol

The expert evaluation is perfomed against four axes:
1. Engineering quality. Standard SE constructs: modularity, error handling, readability, dependency hygiene.
2. Design quality. Conceptual integrity, well-defined abstractions, low cognitive load.
3. Measurement adequacy. Hoefler & Belli / Georges / Mytkowicz criteria.
4. Goal relevance. Does the data produced actually answers the questions stated in Goals of the spec?
