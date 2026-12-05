/* The pgauss program: exit statuses and JSON on standard output (strictly in memory via stdin). */
#include "test.h"
#include <stdlib.h>
#include <sys/wait.h>

static int run_cmd(const char *cmd, char *out, size_t cap) {
    FILE *p = popen(cmd, "r");
    if (!p) return -1;
    const size_t n = fread(out, 1, cap - 1, p);
    out[n] = 0;
    const int status = pclose(p);
    return WIFEXITED(status) ? WEXITSTATUS(status) : -1;
}

int main(int argc, char **argv) {
    if (argc != 2) return 2;
    static char out[1 << 16];
    char cmd[4096];
    snprintf(cmd, sizeof(cmd),
        "printf '3\\n\\nO 0 0 0.1173\\nH 0 0.7572 -0.4692\\nH 0 -0.7572 -0.4692\\n' | '%s' group - 2>/dev/null",
        argv[1]);
    ASSERT_EQ(run_cmd(cmd, out, sizeof(out)), 0);
    ASSERT_TRUE(strstr(out, "\"group\":\"C_{2v}\"") != NULL);

    snprintf(cmd, sizeof(cmd),
        "printf ' Normal termination of Gaussian 16 at Mon Jan 1 00:00:00 2025.\\n' | '%s' log - 2>/dev/null",
        argv[1]);
    ASSERT_EQ(run_cmd(cmd, out, sizeof(out)), 0);
    ASSERT_TRUE(out[0] == '{');

    snprintf(cmd, sizeof(cmd), "'%s' fchk /nonexistent 2>/dev/null", argv[1]);
    ASSERT_EQ(run_cmd(cmd, out, sizeof(out)), 1);

    snprintf(cmd, sizeof(cmd), "'%s' log 2>/dev/null", argv[1]);
    ASSERT_EQ(run_cmd(cmd, out, sizeof(out)), 2);

    snprintf(cmd, sizeof(cmd), "'%s' nothing x 2>/dev/null", argv[1]);
    ASSERT_EQ(run_cmd(cmd, out, sizeof(out)), 2);
    return TEST_END();
}
