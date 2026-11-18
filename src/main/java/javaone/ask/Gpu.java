package javaone.ask;

import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.util.Map;

/** The GPU's name and memory, from nvidia-smi (for the page; the work itself never goes through it). */
final class Gpu {

    private Gpu() {}

    static Map<String, Object> name() {
        try {
            Process p = new ProcessBuilder("nvidia-smi", "--query-gpu=name,memory.used,memory.total,utilization.gpu",
                    "--format=csv,noheader,nounits", "-i", System.getenv().getOrDefault("CUDA_VISIBLE_DEVICES", "0").split(",")[0])
                    .redirectErrorStream(true).start();
            String line;
            try (var r = new BufferedReader(new InputStreamReader(p.getInputStream()))) {
                line = r.readLine();
            }
            p.waitFor();
            String[] f = line.split(",\\s*");
            return Map.of("name", f[0].trim(), "memoryUsedMiB", Long.parseLong(f[1].trim()), "memoryTotalMiB", Long.parseLong(f[2].trim()),
                    "utilization", Integer.parseInt(f[3].trim()));
        } catch (Exception e) {
            return Map.of("name", "unknown GPU");
        }
    }
}
