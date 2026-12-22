package com.dianping;

import com.dianping.entity.SeckillVoucher;
import com.dianping.entity.Shop;
import com.dianping.entity.VoucherOrder;
import com.dianping.service.ISeckillVoucherService;
import com.dianping.service.IVoucherOrderService;
import com.dianping.service.impl.ShopServiceImpl;
import com.dianping.utils.CacheClient;
import com.dianping.utils.RedisConstants;
import com.dianping.utils.RedisIdWorker;
import org.junit.jupiter.api.Test;
import org.springframework.boot.test.context.SpringBootTest;
import org.springframework.data.geo.Point;
import org.springframework.data.redis.connection.RedisGeoCommands;
import org.springframework.data.redis.core.StringRedisTemplate;

import javax.annotation.Resource;
import java.util.ArrayList;
import java.util.List;
import java.util.Map;
import java.util.Set;
import java.util.concurrent.CountDownLatch;
import java.util.concurrent.ExecutorService;
import java.util.concurrent.Executors;
import java.util.concurrent.TimeUnit;
import java.util.stream.Collectors;

@SpringBootTest
class DianpingApplicationTests {

    @Resource
    private ShopServiceImpl shopService;

    @Resource
    private RedisIdWorker redisIdWorker;

    @Resource
    private CacheClient cacheClient;

    @Resource
    private ISeckillVoucherService seckillVoucherService;

    @Resource
    private IVoucherOrderService voucherOrderService;

    @Resource
    private StringRedisTemplate stringRedisTemplate;

    /** 与 seckill.lua 里的 'seckill:order:' 保持一致 */
    private static final String SECKILL_ORDER_KEY = "seckill:order:";

    /**
     * 一键预热：店铺缓存 + 秒杀库存 + 已下单集合。
     * Redis 是纯内存库，虚拟机重启后这三样全部丢失，而 MySQL 里的数据还在，
     * 缺任何一样都会出问题：店铺详情显示"不存在"，抢券则 Lua 直接抛错。
     * 注意：压测中途不要跑，库存会用库里的值覆写 Redis，相当于把已扣的库存加回来。
     */
    @Test
    void warmUp() {
        long begin = System.currentTimeMillis();
        warmUpShopCache();
        warmUpSeckillCache();
        System.out.println("全部预热完成，耗时 " + (System.currentTimeMillis() - begin) + " ms");
    }

    /**
     * 逻辑过期策略必须预热：把全部店铺写入 Redis，
     * 否则 CacheClient.queryWithLogicalExpire 拿不到缓存会直接返回 null（页面显示"店铺不存在"）。
     */
    private void warmUpShopCache() {
        List<Shop> shops = shopService.list();
        for (Shop shop : shops) {
            cacheClient.setWithLogicalExpire(
                    RedisConstants.CACHE_SHOP_KEY + shop.getId(),
                    shop, 20L, TimeUnit.SECONDS);
        }
        System.out.println("预热完成，共 " + shops.size() + " 家店铺");
    }

    /**
     * 秒杀数据预热：seckill:stock:* 和 seckill:order:* 丢失后，
     * seckill.lua 第一行 tonumber(nil) <= 0 会直接抛错。
     * 以数据库为准重建，两边必须一致，否则会出现超卖或静默丢单。
     */
    private void warmUpSeckillCache() {
        List<SeckillVoucher> seckillVouchers = seckillVoucherService.list();

        // 1. 库存：key 不存在时 lua 会报错，所以库存为 0 也要写入，不能跳过
        for (SeckillVoucher sv : seckillVouchers) {
            int stock = sv.getStock() == null ? 0 : sv.getStock();
            stringRedisTemplate.opsForValue().set(
                    RedisConstants.SECKILL_STOCK_KEY + sv.getVoucherId(),
                    String.valueOf(stock));
        }

        // 2. 已下单用户：按券分组，一个用户就是集合里的一个成员
        Map<Long, Set<String>> orderedUsers = voucherOrderService.list().stream()
                .collect(Collectors.groupingBy(
                        VoucherOrder::getVoucherId,
                        Collectors.mapping(o -> o.getUserId().toString(), Collectors.toSet())));

        // 先删后建，避免 Redis 里残留已经不在库中的脏成员
        for (SeckillVoucher sv : seckillVouchers) {
            String orderKey = SECKILL_ORDER_KEY + sv.getVoucherId();
            stringRedisTemplate.delete(orderKey);
            Set<String> userIds = orderedUsers.get(sv.getVoucherId());
            if (userIds != null && !userIds.isEmpty()) {
                stringRedisTemplate.opsForSet().add(orderKey, userIds.toArray(new String[0]));
            }
        }

        System.out.println("秒杀预热完成：库存写入 " + seckillVouchers.size()
                + " 张券，历史下单用户覆盖 " + orderedUsers.size() + " 张券");
    }

//    @Test
//    void testSaveShop(){
//        shopService.saveShop2Redis(1L, 10L);
//    }

    private ExecutorService es = Executors.newFixedThreadPool(500);

    @Test
    void testIdWorker() throws InterruptedException {
        CountDownLatch latch = new CountDownLatch(300);

        Runnable task = () -> {
            for (int i = 0; i < 100; i++) {
                long id = redisIdWorker.nextId("order");
                System.out.println("id = " + id);
            }
            latch.countDown();
        };
        long begin = System.currentTimeMillis();
        for (int i = 0; i < 300; i++) {
            es.submit(task);
        }
        latch.await();
        long end = System.currentTimeMillis();
        System.out.println("time = " + (end - begin));
    }

    @Test
    void loadShopData(){
        List<Shop> list = shopService.list();

        Map<Long, List<Shop>> map = list.stream().collect(Collectors.groupingBy(Shop::getTypeId));

        for (Map.Entry<Long, List<Shop>> entry : map.entrySet()) {
            Long typeId = entry.getKey();
            String key = RedisConstants.SHOP_GEO_KEY + typeId;

            List<Shop> value = entry.getValue();
            List<RedisGeoCommands.GeoLocation<String>> locations = new ArrayList<>();
            for (Shop shop : value) {
                //stringRedisTemplate.opsForGeo().add(key, new Point(shop.getX(), shop.getY()), shop.getId().toString());
                locations.add(new RedisGeoCommands.GeoLocation<>(
                        shop.getId().toString(),
                        new Point(shop.getX(), shop.getY())));
            }
            stringRedisTemplate.opsForGeo().add(key,locations);
        }
    }
}
