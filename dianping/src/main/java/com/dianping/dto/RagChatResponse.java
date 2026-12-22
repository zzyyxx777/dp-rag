package com.dianping.dto;

import com.fasterxml.jackson.annotation.JsonIgnoreProperties;
import com.fasterxml.jackson.annotation.JsonProperty;
import lombok.Data;

import java.util.List;

/**
 * Python RAG 服务的问答响应。
 *
 * <p>只取前端需要的字段；其余（route / entities / confidence / verified /
 * latency / retrieval）由 {@code @JsonIgnoreProperties} 忽略——RestTemplate 使用
 * 默认 ObjectMapper，未声明忽略时遇到未知字段会直接抛异常。</p>
 */
@Data
@JsonIgnoreProperties(ignoreUnknown = true)
public class RagChatResponse {

    private String answer;

    private List<Citation> citations;

    @JsonProperty("session_id")
    private String sessionId;

    private Boolean refused;

    /** True 表示问题涉及订单但未登录，本次未查询任何订单数据。 */
    @JsonProperty("login_required")
    private Boolean loginRequired;

    @Data
    @JsonIgnoreProperties(ignoreUnknown = true)
    public static class Citation {

        /** 券号，Java 侧 tb_voucher.id 的字符串形式。 */
        @JsonProperty("voucher_id")
        private String voucherId;

        private String name;
    }
}
