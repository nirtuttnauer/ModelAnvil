"""Frontier foundation-model program: architecture arithmetic, cluster planning and launch bundles.

This package is the planning and launch-spec layer inside the existing training app
for building a language model from scratch at any size, from an SLM to a Claude-sized
mixture of experts, on rented or self-owned GPU clusters. It is explicit about what
it can do: it sizes architectures, computes and saves plans and exports cluster job
templates. The distributed pretraining trainer itself is not built yet; every plan
carries the blocking gaps from :mod:`modelanvil.runners.training.frontier.readiness`.
"""
