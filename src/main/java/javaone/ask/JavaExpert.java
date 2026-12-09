package javaone.ask;

import dev.langchain4j.service.SystemMessage;
import dev.langchain4j.service.UserMessage;
import dev.langchain4j.service.V;
import io.quarkiverse.langchain4j.RegisterAiService;
import io.smallrye.mutiny.Multi;
import jakarta.enterprise.context.ApplicationScoped;

/** The answering side: Qwen3.8-27B in jitLLM on the GPU, through the Quarkus LangChain4j jitLLM provider. */
@RegisterAiService
@ApplicationScoped
public interface JavaExpert {

    /** The instructions, also shown on the page under "What Qwen3.8-27B was given". */
    String SYSTEM = """
            You are a Java expert. Answer the question using only the numbered sources from the OpenJDK \
            documentation. Cite the sources you use as [1], [2] right after the sentence they support. \
            Each source names the JDK release that delivered it; when sources from different releases disagree, \
            describe the newest and say which release it is in. \
            If the sources do not answer the question, say that briefly, without citing them. Be concise: a short paragraph or a \
            few bullet points, with a small code example only when it helps.""";

    @SystemMessage(SYSTEM)
    @UserMessage("""
            Sources:
            {sources}
            Question: {question}""")
    Multi<String> ask(@V("question") String question, @V("sources") String sources);
}
