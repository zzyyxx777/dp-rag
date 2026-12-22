package com.dianping.dto;

import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Data;

/**
 * 转发给 Python RAG 服务的问答请求。
 *
 * <p>字段名用 {@code @JsonProperty} 显式映射为 snake_case：Python 侧
 * （FastAPI / pydantic）接收的是 {@code session_id} 与 {@code user_id}。
 * {@code userId} 由服务端从登录态注入，**不由前端传入**。</p>
 */
@Data
public class RagChatRequest {

    private String query;

    @JsonProperty("session_id")
    private String sessionId;

    @JsonProperty("user_id")
    private String userId;
}
