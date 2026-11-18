# Sourced by the other scripts: JDK 25, the TornadoVM SDK, and the cuVS libraries jvector-gpu needs.
# Override any of these in the environment.
export JAVA_HOME=${ASK_JAVA_HOME:-$HOME/.sdkman/candidates/java/25.0.2-open}
export PATH=$JAVA_HOME/bin:$PATH
: "${TORNADOVM_HOME:?set TORNADOVM_HOME to a TornadoVM 8.1+ CUDA SDK built for JDK 22+ (it holds tornado-argfile)}"
export TORNADOVM_HOME
ASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export ASK_ROOT
# the chat model (Qwen3.8-27B Q4_0) and the embedding model (Qwen3-Embedding-0.6B Q8_0)
export ASK_CHAT_MODEL=${ASK_CHAT_MODEL:-$HOME/Qwen3.8-27B-Q4_0.gguf}
export ASK_EMBEDDING_MODEL=${ASK_EMBEDDING_MODEL:-$HOME/models/Qwen3-Embedding-0.6B-Q8_0.gguf}
# cuVS (NVIDIA's C library behind jvector-gpu's NN-Descent): downloaded once into ~/.jvector-gpu/cuvs
source "$ASK_ROOT/bin/cuvs-env.sh" >/dev/null || echo "cuVS not found: the index is built on the CPU" >&2
# the JVM flags TornadoVM needs, plus the Vector API jitLLM uses
# TornadoVM sizes its device heap once, when the first model (the embedding model, at start-up) initialises it:
# the budget must cover both models from the start.
ASK_JVM=(@"$TORNADOVM_HOME/tornado-argfile" --add-modules jdk.incubator.vector -Djvector.graph.accelerator=tornadovm
         -Dtornado.device.memory=${ASK_DEVICE_MEMORY:-21GB})
