#include "gdft.h"
#include "test.h"
#include "test_blas.h"

int main(void) {
    Blas bl = test_blas();
    /* Unpack symmetric 2x2 packed triangle [1, 2, 3] -> [1, 2, 2, 3] */
    const double pack[3] = {1.0, 2.0, 3.0};
    double unp[4] = {0};
    gdft_unpack_d(pack, 1, 2, unp, 1);
    ASSERT_NEAR(unp[0], 1.0, 1e-12);
    ASSERT_NEAR(unp[1], 2.0, 1e-12);
    ASSERT_NEAR(unp[2], 2.0, 1e-12);
    ASSERT_NEAR(unp[3], 3.0, 1e-12);

    /* Metric inverse factor on SPD 2x2 */
    const double metric[4] = {2.0, 0.5, 0.5, 2.0};
    float fac[4] = {0};
    int64_t kept = gdft_metric_inv_fac(&bl, metric, 2, 1e-10, fac, 1);
    ASSERT_EQ(kept, -2);

    /* Becke weights for 2 symmetric atoms */
    const float pts[6] = {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
    const int64_t owners[2] = {0, 1};
    const float atoms[6] = {0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f};
    const float inv_d[4] = {0.0f, 0.5f, 0.5f, 0.0f};
    const float adj[4] = {0};
    float w_out[2] = {0};
    gdft_becke(pts, owners, 2, atoms, 2, inv_d, adj, 3, w_out, 1);
    ASSERT_NEAR(w_out[0], 1.0f, 1e-5);
    ASSERT_NEAR(w_out[1], 1.0f, 1e-5);
    return _gdft_test_failures ? 1 : 0;
}
