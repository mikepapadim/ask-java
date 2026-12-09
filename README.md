# Ask Java

**An all-Java RAG app on one GPU.** Ask a question about Java; the answer streams back with the JEPs it comes from.
Both language models, the vector index and the web app run in **one Java process on one GPU**. There's no Python and
no cloud API. The page shows each step as it runs: where the question lands among 8,290 JEP paragraphs, the path
the graph search takes to its neighbours, and the GPU working (busy %, power, memory, tokens per second).

![Ask Java: the four steps, the map of the corpus with the search path, live GPU telemetry, the answer and its sources](docs/ask-java.png)

| Step | Runs on | What | Warm, RTX 4090 |
|---|---|---|---|
| 1 · Embed the question | GPU | Qwen3-Embedding-0.6B (Q8_0) in [jitLLM](https://github.com/beehive-lab/jitllm), on [TornadoVM](https://github.com/beehive-lab/TornadoVM) | 6–12 ms |
| 2 · Search | CPU | a [JVector](https://github.com/datastax/jvector) graph over every paragraph, **built on the GPU at start-up** (cuVS NN-Descent + TornadoVM pruning kernels) | 0.2–0.4 ms (1–3 ms for the first few) |
| 3 · Read the sources | GPU | Qwen3.8-27B (Q4_0) in jitLLM, through the [Quarkus LangChain4j](https://github.com/quarkiverse/quarkus-langchain4j) jitLLM provider | 2.2 s to the first token |
| 4 · Write the answer | GPU | the same model, streaming with `[n]` citations | 47 tokens/s |

## Stack

| | Version | |
|---|---|---|
| JDK | 25.0.2 | Vector API, FFM, Project Leyden AOT cache |
| [TornadoVM](https://github.com/beehive-lab/TornadoVM) | **8.2.0** (CUDA SDK for JDK 22+) | GPU kernels in Java; cuVS provider |
| [jitLLM](https://github.com/beehive-lab/jitllm) | **3.1.0** | GGUF inference in Java on TornadoVM; `EmbeddingSession` |
| [Quarkus](https://quarkus.io) | **4.0.1** | REST + server-sent events |
| [Quarkus LangChain4j jitLLM](https://github.com/quarkiverse/quarkus-langchain4j) | **2.0.0** | the `@RegisterAiService` chat model |
| [JVector](https://github.com/datastax/jvector) | **4.1.0-rc.1** + jvector-gpu ([#783](https://github.com/datastax/jvector/pull/783) graph build + [#794](https://github.com/datastax/jvector/pull/794) compaction, PQ, NVQ) | the graph index, built on the GPU |
| NVIDIA cuVS | cu12 wheels, used as libraries | NN-Descent candidate lists, called from Java via TornadoVM |

Everything is on Maven Central except jvector-gpu, which is still an open pull request (see [JVector with GPU graph builds](#jvector-with-gpu-graph-builds)).

## How it fits together

```mermaid
flowchart LR
  B["Browser<br/>(or bin/ask in a terminal)"] -- "GET /api/ask (SSE)<br/>/api/map · /api/telemetry" --> R
  subgraph JVM["One Java process (JDK 25, Quarkus 4)"]
    R["AskResource"] --> Ret["JavaDocsRetriever<br/>(LangChain4j ContentRetriever)"]
    Ret --> E["JitLLMEmbeddingModel<br/>Qwen3-Embedding-0.6B"]
    Ret --> S["JVectorStore<br/>graph search"]
    R --> AI["JavaExpert<br/>@RegisterAiService"]
    AI --> C["Qwen3.8-27B<br/>jitLLM provider"]
    K["Knowledge (start-up)"] --> G["JVector graph build<br/>jvector-gpu: cuVS + TornadoVM"]
    K --> P["Projection<br/>PCA kernels"]
    T["Telemetry<br/>nvidia-smi sampler"] --> R
  end
  E & C & G & P --> GPU[("One NVIDIA GPU<br/>TornadoVM 8.2 CUDA")]
```

## Quick start

On a machine with an NVIDIA GPU of 24 GB or more, JDK 25 and the TornadoVM 8.2.0 SDK (`sdk install java 25.0.2-open`, `sdk install tornadovm 8.2.0-jdk22plus-cuda`):

```bash
# once: jvector-gpu into ~/.m2 (the one dependency that is not released yet): JVector 4.1.0-rc.1 + PRs #783 and #794
git clone -b 4.1.0-rc.1 https://github.com/datastax/jvector.git && cd jvector
git am ../ask-java/jvector/jvector-gpu-4.1.0-rc.1.mbox
CXX=g++-13 mvn -Pgpu -Drevision=4.1.0-SNAPSHOT -Dmaven.install.skip=false -DskipTests -pl jvector-multirelease,jvector-gpu -am install
cd ../ask-java

bin/build.sh        # the Quarkus app -> target/quarkus-app
bin/index.sh        # once: fetches the 511 JEP pages (about 7 min, politely), embeds every paragraph on the GPU (75 s) -> data/
bin/run.sh          # http://localhost:8080, ready in about 2 s
```

Then open http://localhost:8080, or `bin/ask "What are virtual threads?"` from a second terminal.

### Updating an existing install

After `git pull`, redo the steps whose inputs changed. For the update of 2026-12-09 (JVector #783 + #794, new
retrieval, cleaned corpus), that is all of them:

```bash
# 1. jvector-gpu: replaces 4.1.0-SNAPSHOT in ~/.m2 (a new clone; the old gpu-graph-build checkout is not needed)
git clone -b 4.1.0-rc.1 https://github.com/datastax/jvector.git jvector-rc1 && cd jvector-rc1
git am ../ask-java/jvector/jvector-gpu-4.1.0-rc.1.mbox
CXX=g++-13 mvn -Pgpu -Drevision=4.1.0-SNAPSHOT -Dmaven.install.skip=false -DskipTests -pl jvector-multirelease,jvector-gpu -am install
cd ../ask-java

bin/build.sh        # 2. the app
bin/index.sh        # 3. the index: new chunking (8,290 paragraphs); JEP pages already on disk are reused (about 75 s)
bin/train-aot.sh    # 4. the Leyden cache, if you use it: a cache is only used while it is newer than the build
bin/run.sh
```

In general:

| What changed | Rerun |
|---|---|
| Java sources, `pom.xml`, the page | `bin/build.sh`, then `bin/train-aot.sh` if you use the cache |
| `jvector/*.mbox` | step 1 above, then `bin/build.sh` and `bin/train-aot.sh` |
| `Corpus.java` (how pages become paragraphs) or the embedding model | `bin/index.sh` |
| new JEPs on openjdk.org | `bin/index.sh` (fetches only pages not on disk) |

The app checks that `data/vectors.f32` and `data/chunks.tsv` agree, but it cannot tell an index made by older chunking:
the start-up line `1  corpus  N chunks` should read 8,290 (or more as JEPs are added), not 9,442.

### Requirements

- **GPU:** an NVIDIA GPU with 24 GB (RTX 4090) or more. The 27B model takes about 16 GB and the embedding model about 0.7 GB.
- **TornadoVM:** the 8.2.0 CUDA SDK for JDK 22+, which ships the cuVS provider (`share/java/tornado/tornado-cuvs-8.2.0.jar`).
  `bin/env.sh` uses `TORNADOVM_HOME` when it is an 8.2+ SDK, else `~/.sdkman/candidates/tornadovm/8.2.0-jdk22plus-cuda`
  (shell profiles often point `TORNADOVM_HOME` at an older SDK; the scripts say when they pass it over). Set
  `ASK_TORNADOVM_HOME` to force one. The scripts refuse an SDK older than 8.2.
- **Models:**
  - `~/Qwen3.8-27B-Q4_0.gguf`, or set `ASK_CHAT_MODEL`;
  - `~/models/Qwen3-Embedding-0.6B-Q8_0.gguf` from
    [Qwen/Qwen3-Embedding-0.6B-GGUF](https://huggingface.co/Qwen/Qwen3-Embedding-0.6B-GGUF), or set `ASK_EMBEDDING_MODEL`.
- **cuVS:** `bin/cuvs-env.sh` downloads NVIDIA's `libcuvs-cu12` wheels once into `~/.jvector-gpu/cuvs`. pip is used
  only as an archive fetcher. Without cuVS the graph is built on the CPU and everything else works.

### JVector with GPU graph builds

jvector-gpu is two open pull requests from the public `foosekis4j/jvector` fork:
[datastax/jvector#783](https://github.com/datastax/jvector/pull/783) (`gpu-graph-build`: the `GraphBuildAccelerator`
SPI, cuVS NN-Descent candidates and TornadoVM pruning kernels) and
[#794](https://github.com/datastax/jvector/pull/794) (`gpu-compaction`, stacked on it: GPU compaction, PQ training
and encoding, NVQ encoding). The app uses both, rebased onto JVector `4.1.0-rc.1` with TornadoVM 8.2.0 and installed
as `4.1.0-SNAPSHOT`. The branches do not rebase onto the tag without a conflict in `jvector-examples`, so the resolved
series is in this repo: `jvector/jvector-gpu-4.1.0-rc.1.mbox` (21 commits, authorship kept), applied with `git am`.
The app uses the graph build; at 8,290 vectors held in memory, PQ, NVQ and compaction have nothing to do.

JVector's root pom skips `install` by default (`maven.install.skip`), hence `-Dmaven.install.skip=false`. Its native
module needs g++ 12 or newer (`CXX=g++-13`).

## The page

- **Four steps** light up as they run. Each shows what it does, where it runs (GPU or CPU) and how long it took.
- **Where the question lands:**
  - **The dots:** a map of all 8,290 paragraphs, coloured by JEP area (language, core libraries, HotSpot, other).
  - **The question** drops in as a diamond.
  - **The search path:** the graph search's hops animate, dashed on the upper layers and solid on layer 0. Then the
    sources light up, numbered as in the answer, and the map zooms in on them.
  - **Controls:** scroll to zoom, drag to move, double-click to reset, hover for a JEP's title, click to open it.
- **The GPU, live:**
  - **Sparklines** for busy %, power, memory and answer speed, from `nvidia-smi` every 0.5 s, over the last two minutes.
  - **Shaded bands** mark steps 1–2, step 3 and step 4, so you can see the GPU go from idle to 99% and ~380 W when the
    27B model writes. Hover a sparkline for any earlier moment.
  - **A history table** of the last questions.
- **The answer** streams with `[n]` citations. Hover one to highlight its source card and its dot on the map.
- **What Qwen3.8-27B was given:** the whole prompt, under the answer.
- **How this process started:** every start-up step with its time, whether Leyden was used, and GPU memory.

### How the sources are chosen

Most Java features went through several JEPs: incubator and preview rounds, then the final one. For "how do I call C
without JNI?" the nearest paragraphs are the FFM API's incubator and preview JEPs (412, 419, 424: JDK 17–19), whose API
names have changed since. An answer built from them is out of date. So:

- **Newest version first.** `Corpus.jeps` reads each JEP page's status and release, and groups the JEPs of one feature
  by title ("Foreign Function & Memory API (Second Incubator)" → "foreign function & memory api"). A short list of
  renamed features covers the rest (Foreign Linker API, Foreign-Memory Access API → FFM API; Unnamed Classes → Compact
  Source Files; Statements before super → Flexible Constructor Bodies...). When the search lands on a superseded JEP,
  the retriever uses the newest delivered JEP of that feature instead: its paragraph closest to the question. The page
  marks it "newer than JEP 419".
- **Five features, not five copies.** At most two paragraphs per feature, from the nearest 100 candidates; when fewer
  than five features are near, more paragraphs of the same ones.
- **The release is in the prompt.** Each source reads "[1] JEP 454: Foreign Function & Memory API (JDK 22)", and the
  model is told to describe the newest when sources from different releases disagree.
- **Each paragraph knows its project.** Every paragraph is embedded under a header naming its JEP's project (from the
  JEP's discussion list, e.g. valhalla-dev) and release: "JEP 401: Value Objects (Preview) / Project Valhalla · JDK 28".
  Questions name projects that the paragraphs rarely repeat. JEP 401 says "Valhalla" twice, while the Vector API JEPs,
  which plan to use value classes, say it 13 times. Without the header, "What is a value class in Valhalla?" ranked
  JEP 401 18th, behind eight Vector API JEPs; with it, 1st. Only the vectors change: the page shows the paragraphs as
  they are, and the prompt gets the header next to each source's title.
- **Only the JEP's text.** The pages' site navigation and footer are cut off before chunking (they were 10% of the
  paragraphs, and what an off-topic question found); chunks start at a sentence, line or word.

### About the map

The embeddings have 1024 dimensions. The map is their **shadow on a plane**: the two principal components of the corpus
(PCA). These are computed at every start-up by power iteration on the GPU: `y = X·v` and `z = Xᵀ·y` as two TornadoVM
`KernelContext` kernels, 40 iterations per component, 160 launches, about 0.1 s. The GPU result matches the CPU's
(|cos| = 1.000000 on both axes). Points close on the map are often close in meaning, not always, so the search path
can jump across the plane.

The path is a **replay for display**. After the timed search, `JVectorStore.trace` walks the same graph with the same
similarity: greedy down the upper layers, then best-first on layer 0. It records the hops. The search the app times
and uses is JVector's own `GraphSearcher`, and the trace adds nothing to its numbers.

### Ask from a terminal (SSH, no browser)

```bash
bin/ask "How do I call a C function from Java without JNI?"     # one question
bin/ask                                                         # a loop; an empty line quits
bin/ask --prompt "What are virtual threads?"                    # also print what Qwen3.8-27B was given
```

```
 1 Understand the question    GPU Qwen3-Embedding: 35 tokens → 1 vector                   12 ms
 2 Find the right JEPs        CPU JVector: the closest of 8,290 paragraphs               2.6 ms
   [1] JEP 454: Foreign Function & Memory API               JDK 22  85% close  https://openjdk.org/jeps/454  (newer than JEP 419)
   ...
 3 Read the sources           GPU Qwen3.8-27B reads the question and the 5 sources        2.2 s
   Answer
   To call a C function from Java without JNI, use the Foreign Function & Memory (FFM) API introduced in JDK 22 [1] ...
 4 Write the answer           GPU Qwen3.8-27B: 220 tokens, [n] = source n                47 tok/s
   GPU peak 98% busy · 362 W · 18.5 of 24 GB memory
```

`bin/ask` is a single-file Java program (`bin/AskCli.java`) run by the `java` launcher. It talks to `$ASK_URL`
(default http://localhost:8080).

### Open it from another machine

The app listens on every interface, port 8080. From a laptop, tunnel through SSH and open http://localhost:8080:

```bash
ssh -L 8080:localhost:8080 <user>@<gpu-machine>
```

### The API

| | |
|---|---|
| `GET /api/ask?q=…` | server-sent events: `sources` (with timings and the map's `query`/`hops`), then `token`s, then `done` (time to first token, tok/s, GPU peaks) |
| `GET /api/map` | every paragraph's map position (float32 x,y, base64), area and JEP; how the projection was made |
| `GET /api/telemetry` | server-sent GPU samples every 0.5 s: the last two minutes first, then live |
| `GET /api/status` | the GPU, the index, the models and start-up |

## Measured

RTX 4090, JDK 25.0.2, TornadoVM 8.2.0, jitLLM 3.1.0. 2026-12-09 (8,290 paragraphs, JVector #783 + #794).

| | |
|---|---|
| Index the corpus (`bin/index.sh`, once) | 8,290 paragraphs of 511 JEPs, 7.2M characters, embedded on the GPU in 75 s (about 23,000 tokens/s); fetching the pages the first time takes about 7 min |
| Start-up, with the Leyden AOT cache | **2.0 s** from `java` to ready |
| … JVector graph, 8,290 × 1024, built on the GPU | 1.2 s |
| … the map: PCA on the GPU | 0.1 s |
| … Qwen3-Embedding onto the GPU | 0.3 s |
| Embed a question | 6–12 ms warm (about 1 s for the first one) |
| Search | 0.2–0.4 ms warm (1–3 ms for the first few, while the JIT compiles it) |
| First answer token | about 2.1–2.4 s: the 27B model reads the question and five sources |
| Answer | 47 tokens/s, GPU 98–99% busy, 370–400 W |

An index made before 2026-12-09 still loads, but it has the old chunks (site navigation included, 9,442 paragraphs):
run `bin/index.sh` again (the JEP pages on disk are reused).

### Faster start-up with Leyden (JDK 25)

```bash
bin/train-aot.sh        # one training run: start-up, the GPU index build, both models, one question -> build/ask.aot
bin/run.sh              # uses build/ask.aot from now on; ASK_AOT=0 bin/run.sh starts without it
bin/startup-race.sh     # starts the app without and with the cache: time to ready, and the first question's first token
```

Measured with `bin/startup-race.sh` on the RTX 4090, three runs each, medians (2026-12-09):

| | ready (from `java`) | first question, first token |
|---|---|---|
| plain JVM | 2.29 s | 4.27 s |
| Leyden AOT cache | 2.04 s (−11%) | 4.09 s (−4%) |

The gain is small because most of both is GPU work that a class cache cannot skip: CUDA set-up, cuVS and the graph
build at start-up, and loading 16 GB of weights for the first question. The JVM's own share, loading and linking the
classes of Quarkus, LangChain4j, jitLLM and TornadoVM, is what the cache removes. `bin/run.sh` uses the cache only
while it is newer than the build, so run `bin/train-aot.sh` again after `bin/build.sh`. The scripts start Java from an
empty directory (`build/run`), because the TornadoVM argfile puts `.` on the module path and an AOT cache needs it
empty.

While writing the cache, the JVM logs `[error][aot] archivedBootLayer not available, disabling full module graph`. That is
expected: with TornadoVM's module flags the full module graph is not archived (the same on JDK 25, 26 and 27-ea). The
classes are, and that is where the gain above comes from. The cache works when the start-up line says `Leyden AOT cache
ask.aot` and the page shows the Leyden badge.

## Layout

```
src/main/java/javaone/ask/
  corpus/Corpus.java              JEP HTML -> chunks (title, URL, text), chunks.tsv; each JEP's area for the map
  embed/JitLLMEmbeddingModel.java a LangChain4j EmbeddingModel over jitLLM's EmbeddingSession
  store/JVectorStore.java         the JVector graph: GPU build (TornadoGraphBuildAccelerator), CPU search, trace
  store/Projection.java           the map: PCA by power iteration, two TornadoVM KernelContext kernels
  Indexer.java                    corpus -> vectors.f32 (run once)
  Knowledge.java                  start-up: chunks + vectors, graph, map, embedding model
  JavaDocsRetriever.java          a LangChain4j ContentRetriever, with per-step timings
  JavaExpert.java                 the @RegisterAiService that answers (streams a Multi<String>)
  Telemetry.java                  nvidia-smi sampler: ring buffer + SSE broadcast, the question's phase, live tok/s
  AskResource.java                /api/ask, /api/map, /api/telemetry, /api/status
src/main/resources/META-INF/resources/
  index.html                      the page
  viz.js                          the map and the GPU panel (canvas, no libraries)
bin/   env.sh build.sh index.sh run.sh ask AskCli.java train-aot.sh startup-race.sh cuvs-env.sh
tools/ fetch-jeps.sh (the JEP pages, politely) · shot.mjs (headless-Chrome screenshot + console-error check)
```

`node tools/shot.mjs "<question>" docs/ask-java.png` asks the running app a question in headless Chrome, writes the
screenshot and fails on any console error or horizontal scroll (`SHOT_WIDTH=390` for a phone).

## Configuration

`bin/env.sh` sets these for every script:

| Variable | Default |
|---|---|
| `ASK_TORNADOVM_HOME` | `$TORNADOVM_HOME`, else `~/.sdkman/candidates/tornadovm/8.2.0-jdk22plus-cuda` (8.2+ required) |
| `ASK_JAVA_HOME` | `~/.sdkman/candidates/java/25.0.2-open` |
| `ASK_CHAT_MODEL` | `~/Qwen3.8-27B-Q4_0.gguf` |
| `ASK_EMBEDDING_MODEL` | `~/models/Qwen3-Embedding-0.6B-Q8_0.gguf` |
| `ASK_DEVICE_MEMORY` | `21GB`: TornadoVM's device budget for both models, fixed when the first model initialises it |
| `ASK_AOT` | `1`; `0` starts without the Leyden cache |

`src/main/resources/application.properties`:

| Property | Default | |
|---|---|---|
| `quarkus.langchain4j.jitllm.chat-model.model-name` / `quantization` | `local/Qwen3.8-27B` / `Q4_0` | the chat model, found under `models/` (linked by `bin/build.sh`: the provider resolves it at build time) |
| `quarkus.langchain4j.jitllm.chat-model.device-memory` | `21GB` | TornadoVM's device budget, shared by both models |
| `quarkus.langchain4j.jitllm.chat-model.max-tokens` | `6144` | context: prompt (5 sources) + answer |
| `ask.embedding-model` | `$ASK_EMBEDDING_MODEL` | the embedding GGUF |
| `ask.jeps` | `corpus/jeps` | the JEP pages, read for each JEP's area on the map |
| `ask.gpu-index` | `true` | build the graph and the map on the GPU (`false`: the CPU) |

## Troubleshooting

| Symptom | Cause |
|---|---|
| `TornadoVM SDK at … is '7.2.0'` | `TORNADOVM_HOME` points at an old SDK: set `ASK_TORNADOVM_HOME` |
| `UnsupportedClassVersionError … TornadoNativeArray` | a JDK 21 TornadoVM SDK under JDK 25: use the `jdk22plus` SDK |
| `jvector-gpu declined (see log): JVector CPU build` | cuVS not found (`bin/cuvs-env.sh`), or not enough GPU/host memory |
| Port 8080 busy | another copy is running; only one fits, because the models take the GPU's memory |
| The first answer is slow | Qwen3.8-27B loads with the first question (the provider is lazy): about 4 s to the first token, then 2.2 s |
| No GPU panel | `nvidia-smi` is not on `PATH`; everything else works |

## Notes

- **Embeddings:**
  - the vector is Qwen3-Embedding's last-token hidden state, L2-normalised (jitLLM `EmbeddingSession`);
  - queries get the model's instruction prefix (`Instruct: … Query:`); documents don't;
  - the graph uses dot product, which equals cosine on unit vectors.
- **Answers:** the AI service is told to answer only from the numbered sources and to cite them. With nothing
  relevant retrieved, it says so.
- **One request at a time:** the Quarkus provider generates through one session.
