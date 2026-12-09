import java.io.BufferedReader;
import java.io.InputStreamReader;
import java.net.URI;
import java.net.URLEncoder;
import java.net.http.HttpClient;
import java.net.http.HttpRequest;
import java.net.http.HttpResponse;
import java.nio.charset.StandardCharsets;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.regex.Matcher;
import java.util.regex.Pattern;

/**
 * Ask Java from a terminal: the same four steps as the page, the sources, and the answer as it streams.
 *
 * <pre>
 *   bin/ask "What are virtual threads?"      one question
 *   bin/ask                                  ask in a loop (empty line or Ctrl-D quits)
 *   bin/ask --prompt "..."                   also print what Qwen3.8-27B was given
 * </pre>
 *
 * Talks to a running app ({@code bin/run.sh}) at {@code $ASK_URL}, default http://localhost:8080. Plain Java: a
 * single-file program run by the {@code java} launcher, with a minimal JSON reader for the server-sent events.
 */
public class AskCli {

    static final String R = "\u001b[0m", B = "\u001b[1m", DIM = "\u001b[2m", ORANGE = "\u001b[38;5;214m",
            GREEN = "\u001b[38;5;112m", BLUE = "\u001b[38;5;75m", VIOLET = "\u001b[38;5;141m", CODE = "\u001b[38;5;223m";

    static final HttpClient HTTP = HttpClient.newHttpClient();
    static String base;
    static boolean showPrompt;
    static int nSources = 5;

    public static void main(String[] args) throws Exception {
        base = System.getenv().getOrDefault("ASK_URL", "http://localhost:8080");
        List<String> rest = new ArrayList<>();
        for (String a : args) {
            if (a.equals("--prompt")) showPrompt = true;
            else rest.add(a);
        }
        header();
        if (!rest.isEmpty()) {
            ask(String.join(" ", rest));
            return;
        }
        var in = new BufferedReader(new InputStreamReader(System.in));
        while (true) {
            System.out.print(B + ORANGE + "ask> " + R);
            System.out.flush();
            String q = in.readLine();
            if (q == null || q.isBlank()) break;
            ask(q.strip());
        }
    }

    /** One line about the machine, from /api/status. */
    static void header() {
        try {
            String s = HTTP.send(HttpRequest.newBuilder(URI.create(base + "/api/status")).build(),
                    HttpResponse.BodyHandlers.ofString()).body();
            @SuppressWarnings("unchecked")
            Map<String, Object> st = (Map<String, Object>) Json.parse(s);
            Map<?, ?> gpu = (Map<?, ?>) st.get("gpu"), up = (Map<?, ?>) st.get("startup"), idx = (Map<?, ?>) st.get("index");
            System.out.printf("%n%sAsk Java%s  %s%s%s · Java %s · %s · %s paragraphs of %s JEPs, index built on the %s%n",
                    B + ORANGE, R, GREEN, gpu.get("name"), R, String.valueOf(st.get("java")).split("\\+")[0],
                    Boolean.TRUE.equals(up.get("leyden")) ? ORANGE + "Leyden AOT cache" + R : "no AOT cache",
                    num(st.get("chunks")), up.get("jeps"), idx.get("where"));
            System.out.printf("%sQuestion → embedding (GPU) → JVector search (CPU) → Qwen3.8-27B reads the sources and answers (GPU)%s%n%n", DIM, R);
        } catch (Exception e) {
            System.err.println("No Ask Java at " + base + ": start it with bin/run.sh (or set ASK_URL).");
            System.exit(1);
        }
    }

    static void ask(String q) throws Exception {
        System.out.printf("%sQ: %s%s%n%n", B, q, R);
        var req = HttpRequest.newBuilder(URI.create(base + "/api/ask?q=" + URLEncoder.encode(q, StandardCharsets.UTF_8))).build();
        var lines = HTTP.send(req, HttpResponse.BodyHandlers.ofLines()).body().iterator();
        long t0 = System.nanoTime();
        boolean first = true;
        Answer answer = new Answer();
        while (lines.hasNext()) {
            String line = lines.next();
            if (!line.startsWith("data:")) continue;
            @SuppressWarnings("unchecked")
            Map<String, Object> e = (Map<String, Object>) Json.parse(line.substring(5));
            Map<?, ?> st = (Map<?, ?>) e.get("stats");
            switch (String.valueOf(e.get("type"))) {
                case "sources" -> {
                    step(1, "Understand the question", "GPU", "Qwen3-Embedding: " + num(st.get("queryTokens")) + " tokens → 1 vector",
                            num(st.get("embedMillis")) + " ms");
                    step(2, "Find the right JEPs", "CPU", "JVector: the closest of " + num(st.get("indexSize")) + " paragraphs",
                            String.format("%.1f ms", ((Number) st.get("searchMicros")).doubleValue() / 1000));
                    System.out.printf("%n   %sSources%s %s(how close each is to the question in meaning)%s%n", B, R, DIM, R);
                    nSources = ((List<?>) e.get("sources")).size();
                    for (Object o : (List<?>) e.get("sources")) {
                        Map<?, ?> s = (Map<?, ?>) o;
                        String rel = s.get("release") instanceof String r && !r.isEmpty() ? "JDK " + r : "";
                        String newer = s.get("replaced") instanceof String x && !x.isEmpty() ? "  (newer than " + x + ")" : "";
                        System.out.printf("   %s[%s]%s %-52s %s%-6s%s %s%3.0f%% close%s  %s%s%s%s%n", ORANGE + B, num(s.get("n")), R,
                                clip(String.valueOf(s.get("title")), 52), DIM, rel, R, VIOLET, ((Number) s.get("score")).doubleValue() * 100, R,
                                DIM, s.get("url"), newer, R);
                    }
                    if (showPrompt) {
                        System.out.printf("%n   %sWhat Qwen3.8-27B is given%s%n%s%s%s%n", B, R, DIM, indent(String.valueOf(e.get("text"))), R);
                    }
                    System.out.println();
                    String note = Boolean.TRUE.equals(st.get("coldModel")) ? " (first question: loading Qwen3.8-27B, 16 GB, onto the GPU first)" : "";
                    System.out.printf(" %s3%s %-26s %sGPU%s Qwen3.8-27B reads the question and the " + nSources + " sources%s%s …%s",
                            B, R, "Read the sources", GREEN, R, DIM, note, R);
                    System.out.flush();
                }
                case "token" -> {
                    if (first) {
                        first = false;
                        System.out.printf("\r\u001b[2K %s3%s %-26s %sGPU%s %-52s %s%8s%s%n%n   %sAnswer%s%n   ", B, R, "Read the sources",
                                GREEN, R, "Qwen3.8-27B reads the question and the " + nSources + " sources", B, secs(System.nanoTime() - t0), R, B, R);
                    }
                    answer.write(String.valueOf(e.get("text")));
                }
                case "done" -> {
                    answer.end();
                    System.out.printf("%n%n");
                    step(4, "Write the answer", "GPU", "Qwen3.8-27B: " + num(st.get("tokens")) + " tokens, [n] = source n",
                            String.format("%.0f tok/s", ((Number) st.get("tokensPerSecond")).doubleValue()));
                    if (st.get("gpu") instanceof Map<?, ?> g && g.get("peakUtil") != null) {
                        System.out.printf("%n   %sGPU%s peak %s%% busy · %.0f W · %.1f of %.0f GB memory%n", GREEN, R, num(g.get("peakUtil")),
                                ((Number) g.get("peakPowerW")).doubleValue(), ((Number) g.get("memUsedMiB")).doubleValue() / 1024,
                                ((Number) g.get("memTotalMiB")).doubleValue() / 1024);
                    }
                    System.out.printf("%n%s   %s end to end · every step ran in the Java process on this machine%s%n%n", DIM,
                            secs(((Number) st.get("totalMillis")).longValue() * 1_000_000), R);
                }
                case "error" -> System.out.printf("%n%s   The answer failed: %s%s%n%n", ORANGE, e.get("text"), R);
                default -> { }
            }
        }
    }

    static void step(int n, String name, String where, String what, String value) {
        System.out.printf(" %s%d%s %-26s %s%s%s %-52s %s%8s%s%n", B, n, R, name, where.equals("GPU") ? GREEN : BLUE, where, R,
                clip(what, 52), B, value, R);
    }

    /** Streams the answer: wraps at the terminal's width, colours [n] and code, indents. */
    static final class Answer {
        final StringBuilder pending = new StringBuilder();
        boolean inCode;
        int col;
        final int width = Math.max(60, Math.min(110, termWidth() - 6));

        void write(String text) {
            pending.append(text);
            int nl;
            while ((nl = pending.indexOf("\n")) >= 0) {
                emit(pending.substring(0, nl));
                pending.delete(0, nl + 1);
                newline();
            }
            // print whole words as they complete; keep the last partial word
            int cut = pending.lastIndexOf(" ");
            if (cut >= 0 && !inCode) {
                emit(pending.substring(0, cut + 1));
                pending.delete(0, cut + 1);
            }
            System.out.flush();
        }

        void end() {
            emit(pending.toString());
            pending.setLength(0);
            System.out.print(R);
            bold = false;
        }

        void newline() {
            if (bold) System.out.print(R);
            System.out.print("\n   ");
            if (bold) System.out.print(B);
            col = 0;
        }

        void emit(String s) {
            if (s.strip().startsWith("```")) {
                inCode = !inCode;
                System.out.print(inCode ? CODE : R);
                return;
            }
            if (inCode) {
                System.out.print(CODE + "  " + s + R);
                col += s.length();
                return;
            }
            for (String word : s.split("(?<= )")) {
                if (col + word.length() > width && col > 0) newline();
                System.out.print(colour(word));
                col += word.length();
            }
        }

        /** Inside **bold**: words arrive one at a time, so a bold span can cover several of them. */
        boolean bold;

        String colour(String w) {
            Matcher m = Pattern.compile("\\[(\\d)\\]").matcher(w);
            String out = m.replaceAll(ORANGE + B + "[$1]" + R + (bold ? B : ""));
            out = out.replaceAll("`([^`]+)`", CODE + "$1" + R + (bold ? B : ""));
            StringBuilder sb = new StringBuilder();
            int i, from = 0;
            while ((i = out.indexOf("**", from)) >= 0) {
                sb.append(out, from, i);
                bold = !bold;
                sb.append(bold ? B : R);
                from = i + 2;
            }
            return sb.append(out.substring(from)).toString();
        }
    }

    static int termWidth() {
        try {
            String c = System.getenv("COLUMNS");
            if (c != null) return Integer.parseInt(c);
            Process p = new ProcessBuilder("sh", "-c", "stty size < /dev/tty").start();
            String[] f = new String(p.getInputStream().readAllBytes()).trim().split(" ");
            return Integer.parseInt(f[1]);
        } catch (Exception e) {
            return 100;
        }
    }

    static String num(Object o) {
        return o instanceof Number n ? String.format("%,d", n.longValue()) : String.valueOf(o);
    }

    static String secs(long nanos) {
        double ms = nanos / 1e6;
        return ms >= 1000 ? String.format("%.1f s", ms / 1000) : String.format("%.0f ms", ms);
    }

    static String clip(String s, int n) {
        return s.length() <= n ? s : s.substring(0, n - 1) + "…";
    }

    static String indent(String s) {
        return "   " + s.replace("\n", "\n   ");
    }

    /** Just enough JSON for the app's events: objects, arrays, strings, numbers, booleans, null. */
    static final class Json {
        final String s;
        int i;

        Json(String s) {
            this.s = s;
        }

        static Object parse(String s) {
            return new Json(s.strip()).value();
        }

        Object value() {
            ws();
            char c = s.charAt(i);
            if (c == '{') {
                i++;
                var m = new java.util.LinkedHashMap<String, Object>();
                ws();
                if (s.charAt(i) == '}') { i++; return m; }
                while (true) {
                    ws();
                    String k = string();
                    ws(); i++; // :
                    m.put(k, value());
                    ws();
                    if (s.charAt(i++) == '}') return m;
                }
            }
            if (c == '[') {
                i++;
                var l = new ArrayList<Object>();
                ws();
                if (s.charAt(i) == ']') { i++; return l; }
                while (true) {
                    l.add(value());
                    ws();
                    if (s.charAt(i++) == ']') return l;
                }
            }
            if (c == '"') return string();
            if (s.startsWith("true", i)) { i += 4; return true; }
            if (s.startsWith("false", i)) { i += 5; return false; }
            if (s.startsWith("null", i)) { i += 4; return null; }
            int j = i;
            while (i < s.length() && "+-0123456789.eE".indexOf(s.charAt(i)) >= 0) i++;
            String n = s.substring(j, i);
            return n.contains(".") || n.contains("e") || n.contains("E") ? (Number) Double.parseDouble(n) : (Number) Long.parseLong(n);
        }

        String string() {
            i++; // "
            var b = new StringBuilder();
            while (true) {
                char c = s.charAt(i++);
                if (c == '"') return b.toString();
                if (c != '\\') { b.append(c); continue; }
                char e = s.charAt(i++);
                switch (e) {
                    case 'n' -> b.append('\n');
                    case 't' -> b.append('\t');
                    case 'r' -> b.append('\r');
                    case 'b' -> b.append('\b');
                    case 'f' -> b.append('\f');
                    case 'u' -> { b.append((char) Integer.parseInt(s.substring(i, i + 4), 16)); i += 4; }
                    default -> b.append(e);
                }
            }
        }

        void ws() {
            while (i < s.length() && Character.isWhitespace(s.charAt(i))) i++;
        }
    }
}
