package javaone.ask;

import io.quarkus.runtime.ShutdownEvent;
import io.quarkus.runtime.StartupEvent;
import io.smallrye.mutiny.Multi;
import io.smallrye.mutiny.operators.multi.processors.BroadcastProcessor;
import jakarta.enterprise.context.ApplicationScoped;
import jakarta.enterprise.event.Observes;
import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.ArrayDeque;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.concurrent.atomic.AtomicInteger;
import java.util.concurrent.atomic.AtomicReference;

/**
 * Live GPU numbers for the page: utilisation, memory, power, temperature and SM clock, sampled from
 * {@code nvidia-smi -lms} on a virtual thread, plus what the app is doing at that moment (the phase of the current
 * question) and the answer's live tokens per second. The last {@link #HISTORY} samples are kept, so a page that
 * opens late still draws a full chart. The work itself never goes through nvidia-smi.
 */
@ApplicationScoped
public class Telemetry {

    static final int PERIOD_MS = 500;
    static final int HISTORY = 240;   // two minutes

    /** One sample. {@code phase}: idle, embed, search, prefill, decode. */
    public record Sample(long t, int util, long memUsedMiB, long memTotalMiB, double powerW, double powerLimitW,
                         int tempC, int smMHz, String phase, double tokensPerSecond) {}

    private final ArrayDeque<Sample> history = new ArrayDeque<>();
    private final BroadcastProcessor<Sample> live = BroadcastProcessor.create();
    private final AtomicReference<String> phase = new AtomicReference<>("idle");
    /** Tokens decoded since the last sample, for the live rate. */
    private final AtomicInteger tokens = new AtomicInteger();
    private volatile String gpuName = "unknown GPU";
    private volatile Process smi;
    private volatile Thread reader;

    void start(@Observes StartupEvent e) {
        reader = Thread.ofVirtual().name("gpu-telemetry").start(this::sample);
    }

    void stop(@Observes ShutdownEvent e) {
        Process p = smi;
        if (p != null) p.destroy();
        if (reader != null) reader.interrupt();
        live.onComplete();
    }

    private void sample() {
        String device = System.getenv().getOrDefault("CUDA_VISIBLE_DEVICES", "0").split(",")[0];
        try {
            smi = new ProcessBuilder("nvidia-smi",
                    "--query-gpu=name,utilization.gpu,memory.used,memory.total,power.draw,power.limit,temperature.gpu,clocks.sm",
                    "--format=csv,noheader,nounits", "-i", device, "-lms", String.valueOf(PERIOD_MS))
                    .redirectErrorStream(true).start();
            long last = System.nanoTime();
            try (var r = new BufferedReader(new InputStreamReader(smi.getInputStream()))) {
                String line;
                while ((line = r.readLine()) != null) {
                    String[] f = line.split(",\\s*");
                    if (f.length < 8) continue;
                    gpuName = f[0].trim();
                    long now = System.nanoTime();
                    double tps = tokens.getAndSet(0) / ((now - last) / 1e9);
                    last = now;
                    Sample s = new Sample(System.currentTimeMillis(), integer(f[1]), (long) number(f[2]), (long) number(f[3]),
                            number(f[4]), number(f[5]), integer(f[6]), integer(f[7]), phase.get(), tps);
                    synchronized (history) {
                        history.addLast(s);
                        if (history.size() > HISTORY) history.removeFirst();
                    }
                    live.onNext(s);
                }
            }
        } catch (Exception ex) {
            // no nvidia-smi: the page shows no telemetry, everything else works
        }
    }

    private static double number(String s) {
        try {
            return Double.parseDouble(s.trim());
        } catch (NumberFormatException e) {
            return 0;   // "[N/A]"
        }
    }

    private static int integer(String s) {
        return (int) Math.round(number(s));
    }

    /** The current question's phase; "idle" between questions. */
    public void phase(String p) {
        phase.set(p);
    }

    /** One decoded token. */
    public void token() {
        tokens.incrementAndGet();
    }

    public List<Sample> history() {
        synchronized (history) {
            return new ArrayList<>(history);
        }
    }

    /** The history so far, then each new sample as it comes. */
    public Multi<Sample> stream() {
        return Multi.createBy().concatenating().streams(Multi.createFrom().iterable(history()), live);
    }

    /** The GPU's name and the latest memory reading, for /api/status. */
    public Map<String, Object> gpu() {
        Sample s;
        synchronized (history) {
            s = history.peekLast();
        }
        if (s == null) return Map.of("name", gpuName);
        return Map.of("name", gpuName, "memoryUsedMiB", s.memUsedMiB(), "memoryTotalMiB", s.memTotalMiB(), "utilization", s.util(),
                "powerLimitW", s.powerLimitW());
    }
}
