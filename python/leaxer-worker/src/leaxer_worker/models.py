"""ModelManager implementation: LRU with pinning, tiers gpu → cpu → mmap, memory modes
(gpu | model_offload | sequential_offload, auto picks by free VRAM), ModelState reporting.
Base weights stay resident; LoRA patch sets are applied/removed per descriptor."""
