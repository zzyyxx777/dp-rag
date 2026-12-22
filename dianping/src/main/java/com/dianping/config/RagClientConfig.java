package com.dianping.config;

import org.springframework.beans.factory.annotation.Value;
import org.springframework.context.annotation.Bean;
import org.springframework.context.annotation.Configuration;
import org.springframework.http.client.SimpleClientHttpRequestFactory;
import org.springframework.web.client.RestTemplate;

/**
 * 调用 Python RAG 服务的 HTTP 客户端。
 *
 * <p>超时必须显式设置：RAG 端到端 P95 约 2 秒，多跳检索会更长；不设超时的话，
 * RAG 挂掉时会把 Java 的请求线程一直占住。连接超时短、读取超时留足。</p>
 */
@Configuration
public class RagClientConfig {

    @Bean
    public RestTemplate ragRestTemplate(
            @Value("${rag.connect-timeout-ms:1000}") int connectTimeoutMs,
            @Value("${rag.read-timeout-ms:8000}") int readTimeoutMs) {
        SimpleClientHttpRequestFactory factory = new SimpleClientHttpRequestFactory();
        factory.setConnectTimeout(connectTimeoutMs);
        factory.setReadTimeout(readTimeoutMs);
        return new RestTemplate(factory);
    }
}
