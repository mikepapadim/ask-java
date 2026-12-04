# Sourced by the other scripts: JDK 25, the TornadoVM SDK, and the cuVS libraries jvector-gpu needs.
# Override any of these in the environment.
export JAVA_HOME=${ASK_JAVA_HOME:-$HOME/.sdkman/candidates/java/25.0.2-open}
export PATH=$JAVA_HOME/bin:$PATH
# TornadoVM 8.2.0 CUDA SDK for JDK 22+ (sdk install tornadovm 8.2.0-jdk22plus-cuda); it must hold tornado-argfile
# (ASK_TORNADOVM_HOME wins over TORNADOVM_HOME, which shell profiles often point at an older SDK)
export TORNADOVM_HOME=${ASK_TORNADOVM_HOME:-${TORNADOVM_HOME:-$HOME/.sdkman/candidates/tornadovm/8.2.0-jdk22plus-cuda}}
[ -f "$TORNADOVM_HOME/tornado-argfile" ] || { echo "no TornadoVM SDK at $TORNADOVM_HOME (set ASK_TORNADOVM_HOME)" >&2; return 1 2>/dev/null || exit 1; }
ASK_TORNADOVM_VERSION=$(basename "$(ls "$TORNADOVM_HOME"/share/java/tornado/tornado-api-*.jar 2>/dev/null | head -1)" .jar)
ASK_TORNADOVM_VERSION=${ASK_TORNADOVM_VERSION#tornado-api-}
case "$ASK_TORNADOVM_VERSION" in
  8.[2-9]*|8.[1-9][0-9]*|9.*) ;;
  *) echo "TornadoVM SDK at $TORNADOVM_HOME is '${ASK_TORNADOVM_VERSION:-unknown}': Ask Java needs 8.2+ for JDK 22+ (set ASK_TORNADOVM_HOME)" >&2
     return 1 2>/dev/null || exit 1 ;;
esac
export ASK_TORNADOVM_VERSION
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
