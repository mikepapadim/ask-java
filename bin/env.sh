# Sourced by the other scripts: JDK 25, the TornadoVM SDK, and the cuVS libraries jvector-gpu needs.
# Override any of these in the environment.
export JAVA_HOME=${ASK_JAVA_HOME:-$HOME/.sdkman/candidates/java/25.0.2-open}
export PATH=$JAVA_HOME/bin:$PATH
# TornadoVM 8.2.0 CUDA SDK for JDK 22+ (sdk install tornadovm 8.2.0-jdk22plus-cuda); it must hold tornado-argfile
# (ASK_TORNADOVM_HOME wins over TORNADOVM_HOME, which shell profiles often point at an older SDK)
# A TORNADOVM_HOME older than 8.2 (or without an SDK) is passed over for the sdkman 8.2.0 SDK, when that is installed.
ask_tornadovm_version() {
  local v
  v=$(basename "$(ls "$1"/share/java/tornado/tornado-api-*.jar 2>/dev/null | head -1)" .jar)
  v=${v#tornado-api-}
  case "$v" in 8.[2-9]*|8.[1-9][0-9]*|9.*) [ -f "$1/tornado-argfile" ] && echo "$v" ;; esac
}
ASK_DEFAULT_TORNADOVM=$HOME/.sdkman/candidates/tornadovm/8.2.0-jdk22plus-cuda
if [ -n "${ASK_TORNADOVM_HOME:-}" ]; then
  export TORNADOVM_HOME=$ASK_TORNADOVM_HOME
elif [ -n "${TORNADOVM_HOME:-}" ] && [ -n "$(ask_tornadovm_version "$TORNADOVM_HOME")" ]; then
  :
else
  [ -n "${TORNADOVM_HOME:-}" ] && [ "$TORNADOVM_HOME" != "$ASK_DEFAULT_TORNADOVM" ] && [ -n "$(ask_tornadovm_version "$ASK_DEFAULT_TORNADOVM")" ] \
    && echo "(TORNADOVM_HOME=$TORNADOVM_HOME is not a TornadoVM 8.2+ SDK: using $ASK_DEFAULT_TORNADOVM)" >&2
  export TORNADOVM_HOME=$ASK_DEFAULT_TORNADOVM
fi
ASK_TORNADOVM_VERSION=$(ask_tornadovm_version "$TORNADOVM_HOME")
if [ -z "$ASK_TORNADOVM_VERSION" ]; then
  echo "no TornadoVM 8.2+ SDK at $TORNADOVM_HOME: Ask Java needs the 8.2.0 CUDA SDK for JDK 22+" >&2
  echo "  sdk install tornadovm 8.2.0-jdk22plus-cuda, or set ASK_TORNADOVM_HOME" >&2
  return 1 2>/dev/null || exit 1
fi
export ASK_TORNADOVM_VERSION
ASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
export ASK_ROOT
# the chat model (Qwen3.8-27B Q4_0) and the embedding model (Qwen3-Embedding-0.6B Q8_0)
export ASK_CHAT_MODEL=${ASK_CHAT_MODEL:-$HOME/Qwen3.8-27B-Q4_0.gguf}
export ASK_EMBEDDING_MODEL=${ASK_EMBEDDING_MODEL:-$HOME/models/Qwen3-Embedding-0.6B-Q8_0.gguf}
# cuVS (NVIDIA's C library behind jvector-gpu's NN-Descent): downloaded once into ~/.jvector-gpu/cuvs
# its own argument: a sourced script would otherwise see the caller's arguments as the install directory
source "$ASK_ROOT/bin/cuvs-env.sh" "${ASK_CUVS_DIR:-$HOME/.jvector-gpu/cuvs}" >/dev/null || echo "cuVS not found: the index is built on the CPU" >&2
# the JVM flags TornadoVM needs, plus the Vector API jitLLM uses
# TornadoVM sizes its device heap once, when the first model (the embedding model, at start-up) initialises it:
# the budget must cover both models from the start.
ASK_JVM=(@"$TORNADOVM_HOME/tornado-argfile" --add-modules jdk.incubator.vector -Djvector.graph.accelerator=tornadovm
         -Dtornado.device.memory=${ASK_DEVICE_MEMORY:-21GB})
