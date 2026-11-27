#include "gdft.h"
#include "test.h"

int main(void) {
    const float vals[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    const float wts[4] = {0.5f, 0.5f, 2.0f, 2.0f};
    float out[2] = {0};
    gdft_xc_combine(vals, 2, 1, 2, wts, 1, out);
    ASSERT_NEAR(out[0], 6.5f, 1e-6);
    ASSERT_NEAR(out[1], 9.0f, 1e-6);

    float tgt[16] = {0};
    const int64_t idx[2] = {1, 3};
    const float blk[4] = {5.0f, 1.0f, 1.0f, 7.0f};
    gdft_xc_scatter_add(tgt, 4, idx, 2, blk, 1);
    ASSERT_NEAR(tgt[0], 0.0f, 1e-6);
    ASSERT_NEAR(tgt[1 * 4 + 1], 5.0f, 1e-6);
    ASSERT_NEAR(tgt[1 * 4 + 3], 1.0f, 1e-6);
    ASSERT_NEAR(tgt[3 * 4 + 3], 7.0f, 1e-6);

    ASSERT_TRUE(gdft_xc_nuc_size(10, 3, 1) > 0);
    return _gdft_test_failures ? 1 : 0;
}
