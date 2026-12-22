package com.dianping.controller;

import com.dianping.dto.RagChatRequest;
import com.dianping.dto.RagChatResponse;
import com.dianping.dto.Result;
import com.dianping.dto.UserDTO;
import com.dianping.utils.UserHolder;
import lombok.extern.slf4j.Slf4j;
import org.springframework.beans.factory.annotation.Value;
import org.springframework.web.bind.annotation.PostMapping;
import org.springframework.web.bind.annotation.RequestBody;
import org.springframework.web.bind.annotation.RequestMapping;
import org.springframework.web.bind.annotation.RestController;
import org.springframework.web.client.RestTemplate;

import javax.annotation.Resource;
import java.util.HashMap;
import java.util.Map;

/**
 * 智能客服入口：把用户问题转发给 Python RAG 服务。
 *
 * <p>路径在 {@code MvcConfig} 的白名单里，<b>游客也可以提问</b>：未登录时
 * {@code user_id} 传空串，RAG 侧只回答券规则类问题，涉及订单会返回
 * 「未登录，请登录后再查」；已登录用户的 token 仍由 {@code RefreshTokenInterceptor}
 * 解析并写入 {@code UserHolder}，此处取到真实 id 后照常转发。</p>
 *
 * <p>{@code user_id} 只取登录态（{@code UserHolder}），**不信任前端传值**——RAG 侧
 * 的订单查询完全依赖该身份，伪造它等于查别人的订单。</p>
 *
 * <p>RAG 不可用时返回失败提示，不抛异常：客服问答是附加能力，不应影响主流程。</p>
 */
@Slf4j
@RestController
@RequestMapping("/ai")
public class AiChatController {

    @Resource
    private RestTemplate ragRestTemplate;

    @Value("${rag.base-url:http://127.0.0.1:8000}")
    private String ragBaseUrl;

    @PostMapping("/chat")
    public Result chat(@RequestBody Map<String, String> body) {
        String query = body == null ? null : body.get("query");
        if (query == null || query.trim().isEmpty()) {
            return Result.fail("问题不能为空");
        }

        UserDTO user = UserHolder.getUser();
        RagChatRequest request = new RagChatRequest();
        request.setQuery(query.trim());
        request.setSessionId(body.get("sessionId"));
        // 游客传空串，不传 null：Python 侧 user_id 是 str 字段，收到 null 会校验失败（422）。
        // RAG 收到空 user_id 走游客分支——券规则正常答，订单类问题回「未登录，请登录后再查」。
        request.setUserId(user == null ? "" : String.valueOf(user.getId()));

        RagChatResponse response;
        try {
            response = ragRestTemplate.postForObject(
                    ragBaseUrl + "/chat", request, RagChatResponse.class);
        } catch (Exception e) {
            log.error("调用 RAG 服务失败", e);
            return Result.fail("客服暂时不可用，请稍后再试");
        }
        if (response == null) {
            return Result.fail("客服暂时不可用，请稍后再试");
        }

        Map<String, Object> data = new HashMap<>();
        data.put("answer", response.getAnswer());
        data.put("citations", response.getCitations());
        data.put("sessionId", response.getSessionId());
        data.put("refused", response.getRefused());
        data.put("loginRequired", response.getLoginRequired());
        return Result.ok(data);
    }
}
