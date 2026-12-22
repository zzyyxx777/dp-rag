package com.dianping.mq;

import cn.hutool.json.JSONUtil;
import com.dianping.entity.VoucherOrder;
import com.dianping.service.IVoucherOrderService;
import lombok.extern.slf4j.Slf4j;
import org.apache.rocketmq.spring.annotation.RocketMQMessageListener;
import org.apache.rocketmq.spring.core.RocketMQListener;
import org.redisson.api.RLock;
import org.redisson.api.RedissonClient;
import org.springframework.stereotype.Component;

import javax.annotation.Resource;

/**
 * 秒杀订单 RocketMQ 消费者：按用户加 Redisson 锁后异步建单。
 */
@Slf4j
@Component
@RocketMQMessageListener(
        topic = "${rocketmq.topic.seckill-order}",
        consumerGroup = "seckill-order-consumer-group"
)
public class SeckillOrderConsumer implements RocketMQListener<String> {

    @Resource
    private RedissonClient redissonClient;

    @Resource
    private IVoucherOrderService voucherOrderService;

    @Override
    public void onMessage(String message) {
        VoucherOrder voucherOrder;
        try {
            voucherOrder = JSONUtil.toBean(message, VoucherOrder.class);
        } catch (Exception e) {
            log.error("解析秒杀订单消息失败，message={}", message, e);
            return;
        }
        if (voucherOrder == null || voucherOrder.getUserId() == null
                || voucherOrder.getVoucherId() == null || voucherOrder.getId() == null) {
            log.error("秒杀订单消息字段缺失，message={}", message);
            return;
        }

        RLock lock = redissonClient.getLock("lock:order:" + voucherOrder.getUserId());
        boolean isLock = lock.tryLock();
        if (!isLock) {
            log.error("不允许重复下单，userId={}，orderId={}",
                    voucherOrder.getUserId(), voucherOrder.getId());
            return;
        }
        try {
            voucherOrderService.createVoucherOrder(voucherOrder);
        } finally {
            if (lock.isHeldByCurrentThread()) {
                lock.unlock();
            }
        }
    }
}
