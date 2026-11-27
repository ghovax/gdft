#include "gdft.h"
#include "gdft_arena.h"
#include "test.h"

int main(void) {
    const int64_t owners[5] = {0, 1, 0, 2, 1};
    const float rows[5 * 2] = {1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f, 10.0f};
    float out[3 * 2] = {0};
    gdft_grouped_sum(out, 3, owners, rows, 5, 2);
    ASSERT_NEAR(out[0], 6.0f, 1e-6);
    ASSERT_NEAR(out[1], 8.0f, 1e-6);
    ASSERT_NEAR(out[2], 12.0f, 1e-6);
    ASSERT_NEAR(out[3], 14.0f, 1e-6);
    ASSERT_NEAR(out[4], 7.0f, 1e-6);
    ASSERT_NEAR(out[5], 8.0f, 1e-6);

    const gdft_mark m = gdft_arena_mark();
    float *buf = (float *)gdft_take(16 * sizeof(float));
    ASSERT_TRUE(buf != NULL);
    buf[0] = 42.0f;
    gdft_arena_release(m);
    return _gdft_test_failures ? 1 : 0;
}
