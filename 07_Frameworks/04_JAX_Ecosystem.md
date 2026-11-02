# JAX Ecosystem

JAX is Google's library for array computing with composable function transformations, running on TPUs, GPUs, and CPUs. Its ideas, pure functions and transformations that compose, are worth knowing even for teams that never use it.

**Who uses JAX**: Google DeepMind trained Gemini with JAX and the Pathways runtime on TPUs, by its own account in the Gemini 1.0 technical report (Gemini Team, Google, arXiv 2312.11805, December 2023), and AlphaFold 2 was written in JAX. Google's open Gemma models ship with JAX implementations, and many academic labs use JAX for research. Which framework a company uses internally changes over time and rarely appears in primary sources, so treat lists of users as context and never as a reason to choose.

JAX is not a replacement for PyTorch in all cases but rather a specialized tool for research-heavy workflows.

## JAX Philosophy

### NumPy + Autodiff + XLA

JAX can be described by a simple formula: JAX = NumPy API + Automatic Differentiation + XLA Compilation.

**NumPy API** provides a familiar interface for working with arrays. You import jax.numpy as jnp and work with it exactly as with regular NumPy: create arrays, perform multiplication and addition operations, compute dot products. This makes porting existing NumPy code extremely simple: just replace the import.

**Automatic Differentiation** allows automatic computation of gradients for any Python functions. You wrap your function in grad(), and JAX returns a new function that computes the derivative. For example, for a quadratic function f(x) = x^2 + 3x + 1, the gradient is 2x + 3. JAX can compute first derivatives and higher-order derivatives: simply call grad(grad(f)) for the second derivative or use hessian() for the Hessian matrix.

**XLA Compilation** (Accelerated Linear Algebra) is a just-in-time compiler that optimizes your code. You decorate a function with @jit, and on the first call JAX compiles it into optimized machine code. Subsequent calls execute tens of times faster. The first call may take 100ms (compilation + execution), but all subsequent ones take only 1ms (execution only).

### Functional Paradigm

JAX encourages pure functions: functions without side effects. Unlike PyTorch, where the model contains parameters internally as class attributes (stateful approach), in JAX parameters are passed explicitly as function arguments.

In the PyTorch style, you create a class with nn.Parameter, and weights become part of the model object. When calling forward(x), the function implicitly uses self.weight. In the JAX style, you define a function forward(params, x) that explicitly accepts parameters as a dictionary and returns the result without modifying state.

**Advantages of the functional approach**: easier parallelization: without shared state, different devices can independently process data. Determinism: identical inputs always produce identical results, simplifying reproducibility. Easier debugging: no hidden state, all dependencies are explicit, data flow is easier to trace.

## Key Transformations

JAX provides four core function transformations that can be composed with each other.

### jit: Just-in-Time Compilation

The jit transformation compiles a Python function into optimized XLA code. You decorate a function with @jit or call jit(function). On the first call, JAX traces the function and compiles it. This takes time. On subsequent calls with the same shapes, the cached compiled version is used, running tens of times faster.

**jit limitations**: the function must not have side effects (e.g., modifying global variables or printing). Array dimensions must be known at compile time; otherwise, use static_argnums to mark arguments that affect shapes. Python conditionals (if/else) with data-dependent conditions require special handling via jnp.where or lax.cond.

### grad: Automatic Differentiation

The grad transformation takes a function and returns a new function that computes the gradient with respect to the first argument. For example, for a loss function loss_fn(params, x, y), calling grad(loss_fn) returns a function that computes gradients with respect to params.

A useful variation is value_and_grad, which returns both the function value and gradients simultaneously. This is more efficient than calling the function twice, as the forward pass is reused.

JAX supports derivatives of any order: call grad(grad(f)) for the second derivative or use hessian(f) to compute the full Hessian matrix (matrix of second derivatives).

### vmap: Vectorization

The vmap transformation automatically converts a function operating on a single example into a function operating on a batch of examples. You specify which argument axes to batch over via the in_axes parameter.

For example, the function single_example(x, w) computes a dot product for a single example. vmap(single_example, in_axes=(0, None)) creates a function that applies the operation to each element along the first dimension of x while using the same w for all examples.

Combining vmap with grad is particularly powerful. It enables computing per-example gradients (gradients for each example in a batch separately), which is needed for certain advanced training techniques.

### pmap and shard_map: Parallel Mapping

The pmap transformation distributes computations across multiple devices (GPUs or TPUs). You decorate a function with @pmap, and JAX automatically distributes the first dimension of the input array across available devices. Each device performs computations on its portion of the data in parallel.

This is especially useful for data parallelism in distributed training. Input data must have shape [num_devices,...], where the first dimension corresponds to the number of available devices.

Since JAX 0.8 (October 2025), `pmap` is implemented on top of `jit` and `shard_map`, and the JAX documentation recommends writing new multi-device code as `jit` over `shard_map`. A `shard_map` call takes an explicit device mesh with named axes and partition specs for its inputs and outputs, so one program can split the batch across one axis of devices and the model weights across another. The idea under both is the same: one program runs on every device, each on its own slice of the data (single program, multiple data).

## Ecosystem: Flax, Optax, Orbax

JAX by itself is a low-level library for numerical computation. An ecosystem of specialized libraries is used for building neural networks.

### Flax: Neural Networks

Flax is the primary library for building neural networks in JAX, and it has two APIs. In the original API, Linen, you define models as classes inheriting from nn.Module and use the @nn.compact decorator to define the architecture inside the __call__ method. NNX, released in 2024, lets a module hold its parameters as attributes, much as PyTorch does, and splits the module into a static graph definition and a state pytree (nnx.split and nnx.merge) when a JAX transformation needs a pure function. Both serve the same constraint: JAX transformations work on pure functions with explicit state, and the two APIs differ in where the developer handles that state.

**Key difference from PyTorch in Linen**: parameters exist separately from the model. First, you call model.init(random_key, example_input), which returns a dictionary of parameters. Then for inference you call model.apply(params, input_batch) instead of simply model(input_batch). This follows the JAX functional paradigm: the model does not store state; everything is passed explicitly.

Explicit management of random state via PRNG keys is also important: you create a key via random.PRNGKey(seed) and pass it during initialization for deterministic generation of initial weights.

### Optax: Optimizers

Optax provides gradient optimizers in a functional style. You create an optimizer (e.g., optax.adam(learning_rate)), initialize its state via optimizer.init(params), and in the training step update parameters via optimizer.update(grads, opt_state), which returns updates and a new optimizer state.

A powerful feature of Optax is composability via optax.chain(). You can combine gradient clipping, learning rate schedules (warmup, cosine decay), and the optimizer itself into a single pipeline. For example, adding gradient clipping before Adam with a cosine learning rate schedule is a single line of composition.

### Orbax: Checkpointing

Orbax solves the problem of saving and loading model state. Its checkpointers handle arbitrary nested structures (pytrees): when saving, you pass a dictionary with parameters and optimizer state; when loading, you get the same structure back. A checkpoint manager adds the bookkeeping that long runs need, such as saving every N steps and keeping only the most recent checkpoints, so state can be restored after an interruption.

## JAX vs PyTorch

### When to Choose JAX

**JAX is better for**: TPU workloads with native support, custom research with non-standard operations, when per-example gradients are needed, multi-device training with explicit sharding, and teams that train on TPUs at scale.

**PyTorch is better for**: rapid prototyping, using ready-made models from Hugging Face, breadth of libraries, production serving through PyTorch-based inference engines or ONNX export, and teams already familiar with PyTorch.

The Hugging Face point grew sharper in 2026. Version 5 of the transformers library, released January 26, 2026, removed its TensorFlow and Flax model classes and kept PyTorch as its only backend (transformers v5 release notes and migration guide). A JAX project that wants a Hugging Face architecture now needs a separate JAX implementation of it or a conversion of the weights.

### Comparison Using an MLP Example

**PyTorch approach**: you create a model class with layers as attributes (self.fc1, self.fc2), instantiate the model and move it to GPU via.cuda(). You create an optimizer by passing model.parameters(). In the training loop, you perform a forward pass via model(x), call loss.backward() to compute gradients, optimizer.step() to update weights, and optimizer.zero_grad() to clear gradients.

**JAX/Flax approach**: you define a model with the @nn.compact decorator, but the model does not contain parameters. Parameters are initialized separately via model.init(). The optimizer is created via Optax, and its state is also initialized separately. The training step is typically wrapped in @jax.jit for compilation. Inside, you define a loss function, compute gradients via value_and_grad, obtain updates from the optimizer, and apply them to parameters. Everything is explicit, with no hidden state. Device placement happens automatically.

## Practical Patterns

### PRNG Handling

JAX uses explicit random state management instead of a global random number generator. You create a key via random.PRNGKey(seed) and then "split" it via random.split(key) into several independent subkeys for different operations.

This ensures determinism: the same key always produces the same sequence. A typical pattern for training: at the beginning of an epoch, split the main key; at each step, split again for dropout, data augmentation, and other stochastic operations.

### Pytrees

JAX works with "pytrees": arbitrary nested structures of dict, list, and tuple. Model parameters are typically stored as a nested dictionary.

The function jax.tree.map(fn, tree) applies the function fn to each leaf (terminal array) in the tree. This is convenient for operations like scaling all parameters, applying weight decay, or computing norms. The function jax.tree.leaves(tree) returns a flat list of all leaf nodes. Older code uses jax.tree_map, a name JAX deprecated in April 2024 and removed in April 2025 (JAX changelog, versions 0.4.26 and 0.6.0).

### Debugging

Debugging compiled code is harder than eager execution. For debugging, you can temporarily disable JIT via the context manager with jax.disable_jit(): functions will then execute in eager mode, and you can use regular breakpoints and print.

To print values inside jit-compiled functions, use jax.debug.print() instead of regular print(). Regular print executes during tracing, not on each call, which can be confusing.

## Migration from PyTorch

### Checklist

When transitioning from PyTorch to JAX, follow these steps:

**Replace imports**: torch becomes jax.numpy as jnp, torch.nn becomes flax.nnx (flax.linen in older code), torch.optim becomes optax.

**Explicit state**: all state is now explicit. Parameters are not stored in the model but passed as arguments. Random keys must be created and split manually. Optimizer state is also passed explicitly at each step.

**Pure functions**: avoid mutations and side effects. No assignments like self.parameter =..., no modifications to global state. All function inputs and outputs must be explicit arguments and return values.

**Compilation**: wrap the training step in @jit for performance. Ensure that all array shapes are known statically or use static_argnums for arguments that affect shapes.

### Common Mistakes

**Array mutations**: JAX arrays are immutable. You cannot write x[0] = 1. Instead, use the functional API: x.at[0].set(1), which creates a new array with the modified value.

**Python control flow in jit**: inside @jit, you cannot use Python if with conditions depending on traced array values (the compiler does not know their values). Instead of if x > 0: return x else: return -x, use jnp.where(x > 0, x, -x), which works with arrays and is supported by the compiler.

## JAX in the AI Agent Landscape: Where It Matters

For an AI architect building agentic systems, JAX is not a framework you use directly. It is the infrastructure beneath the models you deploy. Understanding when and why it matters helps make informed decisions about model selection and custom component development.

**Some of the models you use were trained with JAX.** Google DeepMind trained Gemini with JAX on TPUs, by its own account. How a provider trains and serves its models has no effect on how you call them: an API request looks the same whichever framework and chips sit behind it, and providers spread work across chip platforms. Anthropic, for example, described its compute in October 2025 as spread over Google TPUs, Amazon Trainium, and NVIDIA GPUs (Anthropic announcement, October 23, 2025). You do not need JAX to use these models. It helps when you read how frontier models are trained or work on TPUs yourself.

**When an AI architect needs JAX directly.** Custom training loops for fine-tuning where PyTorch's abstractions are limiting (e.g., research on new PEFT methods, per-example gradient computation for data influence analysis). TPU-native workloads, where XLA compilation is JAX's native path. PyTorch's route to TPUs changed in October 2026, when Google and Meta open-sourced TorchTPU, a native backend replacing the deprecated PyTorch/XLA bridge, so measure throughput for both on your own model before assuming an advantage. Custom inference kernels for specialized model architectures (Mamba, hybrid attention, novel quantization schemes) where JAX's composable transformations simplify implementation. Evaluation and interpretability research, computing Hessians, activation patching, and other second-order analysis benefits from JAX's autodiff composability.

**When PyTorch is the right choice (most of the time).** Deploying open-weight models on serving engines such as vLLM or SGLang, which run on PyTorch for GPUs. Fine-tuning with Hugging Face transformers and PEFT. Production inference on NVIDIA GPUs, where most kernels and tooling target PyTorch. Rapid prototyping where the breadth of libraries matters more than compilation speed. Building agent applications needs neither framework: agent frameworks call models over APIs, and the training framework behind a model makes no difference to them.

**The practical decision.** If you are deploying or fine-tuning open-weight models: use PyTorch. If you are building agents on model APIs, the choice does not arise. If you are training models from scratch at scale, doing ML research, or working on Google TPU infrastructure: evaluate JAX, and learn it if you join a team that trains on TPUs. For everyone else, understanding JAX concepts (functional paradigm, composable transformations) improves your thinking about model architecture even if you never write a line of JAX code.

## Key Takeaways

JAX represents a functional paradigm for deep learning with an emphasis on composability of transformations. The core transformations (jit for compilation, grad for automatic differentiation, vmap for vectorization, and pmap or its successor shard_map for parallelization) can be freely combined.

Flax, Optax, and Orbax provide the tools for building and training neural networks in a functional style. Flax's NNX API lets modules hold their parameters and splits the state out when a transformation needs a pure function. Explicit state and random key management requires adaptation from PyTorch developers but offers advantages in determinism and parallelization.

JAX is particularly strong for research and TPU workloads, and Google DeepMind trained Gemini with it. PyTorch is the default for prototyping, fine-tuning, and serving open-weight models, and the Hugging Face transformers library has supported only PyTorch since version 5 (January 2026). Agent builders who call models over APIs need neither.
