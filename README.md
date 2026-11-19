# Ask Java

An all-Java RAG app on one GPU. Ask a question about Java; the answer streams back with the JEPs it comes from.

| Step | Runs on | What |
|---|---|---|
| Embed the question | GPU | Qwen3-Embedding-0.6B (Q8_0) in [jitLLM](https://github.com/beehive-lab/jitllm), on [TornadoVM](https://github.com/beehive-lab/TornadoVM) |
| Search | CPU | a [JVector](https://github.com/datastax/jvector) graph over every chunk, **built on the GPU at start-up** by jvector-gpu (cuVS NN-Descent candidates + TornadoVM pruning kernels) |
| Answer | GPU | Qwen3.8-27B (Q4_0) in jitLLM, through the [Quarkus LangChain4j](https://github.com/quarkiverse/quarkus-langchain4j) jitLLM provider |
| App | CPU | Quarkus REST + server-sent events, a LangChain4j AI service, one HTML page |

The knowledge base is every OpenJDK JEP page (about 500), cut into ~900-character chunks with their titles and links.
No Python and no cloud API. The application code is Java, and so are both models' inference and the index.
cuVS, which builds the index's candidate lists, is NVIDIA's C++ library, called from Java through TornadoVM.

## Measured (RTX 4090, JDK 25, TornadoVM 8.1.1-dev)

| | |
|---|---|
| Index the corpus (`bin/index.sh`) | 9,442 chunks, 8.2M characters, embedded on the GPU in 80 s (about 23,000 tokens/s) |
| Start-up | 1.9 s, including the JVector graph built on the GPU (9,442 x 1024) in 1.1 s |
| Embed a question | 7–15 ms warm (about 1 s for the first one) |
| Search | 0.7–3 ms |
| First answer token | about 2.2 s (the 27B model reads the question and five sources first) |
| Answer | about 47 tokens/s |

## Layout

```
src/main/java/javaone/ask/
  corpus/Corpus.java              JEP HTML -> chunks (title, URL, text), chunks.tsv
  embed/JitLLMEmbeddingModel.java a LangChain4j EmbeddingModel over jitLLM's EmbeddingSession
  store/JVectorStore.java         the JVector graph: GPU build (TornadoGraphBuildAccelerator), CPU search
  Indexer.java                    corpus -> vectors.f32 (run once)
  Knowledge.java                  start-up: load chunks + vectors, build the graph, load the embedding model
  JavaDocsRetriever.java          a LangChain4j ContentRetriever, with per-step timings
  JavaExpert.java                 the @RegisterAiService that answers (streams a Multi<String>)
  AskResource.java                GET /api/ask?q=... (SSE: sources, tokens, numbers), GET /api/status
src/main/resources/META-INF/resources/index.html   the page
bin/  env.sh build.sh index.sh run.sh train-aot.sh startup-race.sh cuvs-env.sh, ask + AskCli.java (terminal client)
tools/fetch-jeps.sh               the JEP pages, one at a time, politely
```

## Requirements

- An NVIDIA GPU with 24 GB (RTX 4090) or more. The 27B model takes about 16 GB, the embedding model about 0.7 GB.
- JDK 25 (`sdk install java 25.0.2-open`).
- A TornadoVM 8.1+ CUDA SDK for JDK 22+, with `TORNADOVM_HOME` pointing at it. It must include the cuVS provider
  (`tornado-cuvs-*.jar` in `share/java/tornado`).
- The models:
  - `~/Qwen3.8-27B-Q4_0.gguf`, or set `ASK_CHAT_MODEL`;
  - `~/models/Qwen3-Embedding-0.6B-Q8_0.gguf` from
    [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), or set
    `ASK_EMBEDDING_MODEL`.
- cuVS: `bin/cuvs-env.sh` downloads NVIDIA's `libcuvs-cu12` wheels once into `~/.jvector-gpu/cuvs` (pip only, used
  as archives). Without cuVS the graph is built on the CPU and the app still works.

## Dependencies that are not released yet

Install these into `~/.m2` once. Each one names the PR it comes from.

```bash
# 1. jitLLM with EmbeddingSession  (beehive-lab/jitllm#274)
git clone -b feat/embedding-session https://github.com/beehive-lab/jitllm.git
(cd jitllm && mvn -DskipTests install)               # io.github.beehive-lab:jitllm:3.0.0-jdk22plus

# 2. The Quarkus LangChain4j jitLLM provider for jitLLM 3.0.0  (quarkiverse/quarkus-langchain4j#3194)
git clone -b jitllm/update-3.0.0 https://github.com/orionpapadakis/quarkus-langchain4j.git
(cd quarkus-langchain4j && mvn -DskipTests -Denforcer.skip -Djitllm.version=3.0.0-jdk22plus \
    -pl model-providers/jitllm/deployment -am install)   # quarkus-langchain4j-jitllm:999-SNAPSHOT

# 3. JVector with the GraphBuildAccelerator SPI, and jvector-gpu  (datastax/jvector#783)
git clone -b gpu-graph-build https://github.com/foosekis4j/jvector.git
(cd jvector && mvn -DskipTests -pl jvector-base,jvector-gpu -am install)   # io.github.jbellis:jvector*:4.0.2-SNAPSHOT
```

## Build and index (once)

```bash
export TORNADOVM_HOME=/path/to/tornadovm-8.1.x-jdk22plus-cuda
bin/build.sh        # Quarkus app -> target/quarkus-app (again after any code change)
bin/index.sh        # fetches the JEPs if needed, embeds every chunk on the GPU -> data/ (about 80 s)
```

`bin/index.sh` prints chunks and tokens per second as it goes. Run it again only when the corpus changes.

## How to run

On the GPU machine:

```bash
cd ask-java
export TORNADOVM_HOME=/path/to/tornadovm-8.1.x-jdk22plus-cuda
bin/run.sh
```

It is ready in about 2 seconds, when it prints `Listening on: http://0.0.0.0:8080`. Ctrl-C stops it. On start-up it
prints what it did, step by step, and whether it used the Leyden AOT cache:

```
Ask Java: starting
  1  corpus      9,442 chunks of 506 JEPs, with their vectors, from .../data                 106 ms
  2  index       JVector graph over 9,442 x 1024 vectors, built on the GPU: cuVS NN-Descent candidates + TornadoVM pruning kernels   1,251 ms
  3  embeddings  Qwen3-Embedding-0.6B-Q8_0 on the GPU (jitLLM + TornadoVM): turns each question into a vector   336 ms
  4  answers     Qwen3.8-27B on the GPU (Quarkus LangChain4j jitLLM): loads with the first question

  Java 25, Leyden AOT cache ask.aot: ready 2,723 ms after `java` started
```

Then it prints one line per question: where each step ran, how long it took, the JEPs it used, and the answer's speed.
At start-up it builds the JVector graph on the GPU and loads Qwen3-Embedding. Qwen3.8-27B loads on the first question, because the
Quarkus provider loads lazily, so the first answer takes a few seconds longer. After that, answers start in about
2 seconds.

Only one copy can run at a time, because the models take the GPU's memory. If port 8080 is busy, another copy is
still running.

### Ask from the terminal (SSH only, no browser)

In a second terminal on the GPU machine:

```bash
bin/ask "How do I call a C function from Java without JNI?"     # one question
bin/ask                                                         # ask in a loop; an empty line quits
bin/ask --prompt "What are virtual threads?"                    # also print what Qwen3.8-27B was given
```

It shows the same four steps as the page, the sources with how close each one is, and the answer as it streams:

```
 1 Understand the question    GPU Qwen3-Embedding: 35 tokens → 1 vector                   12 ms
 2 Find the right JEPs        CPU JVector: the closest of 9,442 paragraphs                1.2 ms

   Sources (how close each is to the question in meaning)
   [1] JEP 419: Foreign Function & Memory API (Second Incubator)   87% close  https://openjdk.org/jeps/419
   ...
 3 Read the sources           GPU Qwen3.8-27B reads the question and the 5 sources        2.2 s

   Answer
   To call a C function from Java without JNI, use the Foreign Function & Memory API ... [4]

 4 Write the answer           GPU Qwen3.8-27B: 234 tokens, [n] = source n                47 tok/s
```

`bin/ask` is a single-file Java program (`bin/AskCli.java`) run by the `java` launcher. It talks to the app at
`$ASK_URL`, default http://localhost:8080.

### Open the page

The app listens on every interface, port 8080.

- **On the GPU machine, or a machine on its network:** http://localhost:8080, or `http://<gpu-machine-ip>:8080`
  from another machine on that network.
- **From anywhere else**, tunnel through the address you SSH into the GPU machine with, keep that session open,
  and open http://localhost:8080:

  ```bash
  ssh -L 8080:localhost:8080 <user>@<gpu-machine-address>        # add -p <port> if SSH is not on 22
  ```

  If the laptop's port 8080 is taken, use `-L 9090:localhost:8080` and open http://localhost:9090.
- **The raw API**, for scripts: `/api/ask` returns server-sent events: first the sources, then the answer, then
  the timings.

  ```bash
  curl -sN "localhost:8080/api/ask?q=What%20are%20virtual%20threads%3F"
  curl -s localhost:8080/api/status        # GPU, index, models, start-up
  ```

The page explains itself:
- four numbered steps that light up as they run, each with what it does, where it runs and how long it took;
- the sources, with how close each one is;
- the exact prompt the 27B model was given, under the answer;
- how the process started, including whether Leyden was used.

### Faster start-up with Leyden (JDK 25)

```bash
bin/train-aot.sh        # one training run: start-up, the GPU index build, both models, one question -> build/ask.aot
bin/run.sh              # uses build/ask.aot from now on; ASK_AOT=0 bin/run.sh starts without it
bin/startup-race.sh     # starts the app without and with the cache, and prints how long each took to be ready
```

The AOT cache (Project Leyden, `-XX:AOTCacheOutput` / `-XX:AOTCache`) holds the classes the training run loaded,
already parsed, verified and linked, so the JVM maps them instead of finding and loading them again. `bin/run.sh`
uses the cache only while it is newer than the build; after `bin/build.sh`, run `bin/train-aot.sh` again. The
scripts start Java from an empty directory (`build/run`), because the TornadoVM argfile puts `.` on the module path
and an AOT cache needs it empty. Train with the GPU free: the training run loads the 27B model.

Measured with `bin/startup-race.sh` on the RTX 4090, three runs each, medians:

| | ready (from `java`) | first question, first token |
|---|---|---|
| plain JVM | 2.95 s | 4.20 s |
| Leyden AOT cache | 2.74 s (−7%) | 4.14 s (−1.5%) |

The gain is small because most of both is GPU work that a class cache cannot skip: CUDA set-up, cuVS and the graph
build at start-up, and loading 16 GB of weights onto the GPU for the first question. The JVM's own share, loading
and linking the classes of Quarkus, LangChain4j, jitLLM and TornadoVM, is what the cache removes.

### Environment

`bin/env.sh` sets these for every script. Override any of them before running:

| Variable | Default |
|---|---|
| `TORNADOVM_HOME` | required: the TornadoVM CUDA SDK for JDK 22+ |
| `ASK_JAVA_HOME` | `~/.sdkman/candidates/java/25.0.2-open` |
| `ASK_CHAT_MODEL` | `~/Qwen3.8-27B-Q4_0.gguf` |
| `ASK_EMBEDDING_MODEL` | `~/models/Qwen3-Embedding-0.6B-Q8_0.gguf` |
| `ASK_DEVICE_MEMORY` | `21GB`, TornadoVM's device budget for both models |

## What the page shows

- **The answer** as it streams, with `[n]` citations. Hovering over one highlights its source.
- **Sources:** the top five chunks, with their similarity and a link to the JEP.
- **Where it ran:** each step, GPU or CPU, and how long it took:
  - the question's embedding (ms);
  - the JVector search (µs);
  - the time to the first token;
  - tokens per second.
- **The header:** the GPU, its memory in use, and how long the graph took to build at start-up.

## Configuration

`src/main/resources/application.properties`:

| Property | Default | |
|---|---|---|
| `quarkus.langchain4j.jitllm.chat-model.model-name` / `quantization` | `local/Qwen3.8-27B` / `Q4_0` | the chat model, found under `models/` (set up by `bin/run.sh`) |
| `quarkus.langchain4j.jitllm.chat-model.device-memory` | `21GB` | TornadoVM's device budget, shared by both models |
| `quarkus.langchain4j.jitllm.chat-model.max-tokens` | `6144` | context: prompt (5 sources) + answer |
| `ask.embedding-model` | `$ASK_EMBEDDING_MODEL` | the embedding GGUF |
| `ask.gpu-index` | `true` | build the JVector graph on the GPU (`false`: JVector's CPU build) |

## Notes

- **Embeddings:**
  - the vector is Qwen3-Embedding's last-token hidden state, L2-normalised;
  - queries get the model's instruction prefix (`Instruct: ... Query:`); documents don't;
  - the graph uses dot product, which equals cosine on unit vectors.
- **Answers:** the AI service is told to answer only from the numbered sources and to cite them. With nothing
  relevant retrieved, it says so.
- **One request at a time:** the Quarkus provider generates through one session.
