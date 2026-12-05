#include "pgauss/pg_route.h"
#include "pgauss/pg_text.h"
#include <stdlib.h>
#include <strings.h>

static int isws(char c) { return c == ' ' || (c >= 9 && c <= 13); }
static int isw(char c) { return (c >= '0' && c <= '9') || ((c | 32) >= 'a' && (c | 32) <= 'z') || c == '_' || (unsigned char)c >= 128; }
static char *lowdup(pg_arena *a, const char *s) { char *d = pg_dup(a, s, strlen(s)); pg_lower(d); return d; }

static void pair(pg_arena *a, pg_val *out, const char *name, const char *value) {
    pg_val *p = pg_arr(a);
    pg_push(a, p, pg_str(a, name));
    pg_push(a, p, pg_str(a, value));
    pg_push(a, out, p);
}
pg_val *pg_route_keywords(pg_arena *a, const char *route) {
    pg_span t = pg_strip(route, strlen(route));
    char *s = pg_alloc(a, t.n + 1), *q = s;
    /* spaces around '=' go, then spaces between a word and '(' */
    for (size_t i = 0; i < t.n; i++) {
        if (isws(t.s[i])) {
            size_t k = i;
            while (k < t.n && isws(t.s[k])) k++;
            if (k < t.n && t.s[k] == '=') { i = k - 1; continue; }
            if (q > s && q[-1] == '=') { i = k - 1; continue; }
            if (k < t.n && t.s[k] == '(' && q > s && isw(q[-1])) { i = k - 1; continue; }
        }
        *q++ = t.s[i];
    }
    *q = 0;
    pg_val *items = pg_split_items(a, s, " \t,"), *out = pg_arr(a);
    for (size_t i = 0; i < pg_len(items); i++) {
        const char *item = pg_s(pg_at(items, i));
        if (*item == '#') { item++; if (*item && strchr("pPnNtT", *item)) item++; }
        if (!*item) continue;
        size_t head = strcspn(item, "=(/");
        if (head > 0 && item[head] == '/') { pair(a, out, item, ""); continue; }
        size_t n = strlen(item);
        const char *open = strchr(item, '(');
        long closing = -1;
        if (open && open > item && !memchr(item, '=', (size_t)(open - item))) closing = pg_balanced(item, n, (size_t)(open - item));
        if (closing > 0 && item[closing] == '/') {
            char *name = pg_dup(a, item, (size_t)(open - item));
            pair(a, out, name, pg_dup(a, open, (size_t)closing - (size_t)(open - item)));
            pair(a, out, pg_fmt(a, "%s%s", name, item + closing), "");
            continue;
        }
        size_t h = strcspn(item, "=(");
        if (h > 0 && item[h] == '(' && item[n - 1] == ')') {
            pair(a, out, pg_dup(a, item, h), pg_dup(a, item + h, n - h));
            continue;
        }
        const char *eq = strchr(item, '=');
        if (eq) pair(a, out, pg_dup(a, item, (size_t)(eq - item)), eq + 1);
        else pair(a, out, item, "");
    }
    return out;
}
pg_val *pg_keyword_options(pg_arena *a, const char *options) {
    pg_val *items = pg_split_items(a, pg_unwrap(a, options), " \t,"), *out = pg_obj(a);
    for (size_t i = 0; i < pg_len(items); i++) {
        const char *o = pg_s(pg_at(items, i)), *eq = strchr(o, '=');
        char *name = pg_dup(a, o, eq ? (size_t)(eq - o) : strlen(o));
        pg_lower(name);
        pg_set(a, out, name, pg_str(a, eq ? eq + 1 : ""));
    }
    return out;
}
const char *pg_speed_level(pg_arena *a, const char *route) {
    pg_val *k = pg_route_keywords(a, route);
    const char *found = NULL, *opts = "";
    int count = 0;
    for (size_t i = 0; i < pg_len(k); i++) {
        const char *name = pg_s(pg_at(pg_at(k, i), 0));
        if (!strcasecmp(name, "exact") || !strcasecmp(name, "fast")) {
            count++;
            found = lowdup(a, name);
            opts = pg_s(pg_at(pg_at(k, i), 1));
        }
    }
    return count == 1 && !*opts ? found : NULL;
}
static int in(const char *s, const char *const *list) {
    for (; *list; list++) if (!strcmp(s, *list)) return 1;
    return 0;
}
pg_val *pg_request(pg_arena *a, const char *route) {
    static const char *const types[] = {"opt", "freq", "irc", "ircmax", "scan", "polar", "admp", "bomd", "force", "stable", "volume", NULL};
    static const char *const excited[] = {"td", "tda", "cis", NULL};
    pg_val *kw = pg_route_keywords(a, route), *all = pg_obj(a);
    for (size_t i = 0; i < pg_len(kw); i++) {
        const char *name = pg_s(pg_at(pg_at(kw, i), 0)), *opts = pg_s(pg_at(pg_at(kw, i), 1));
        if (!strchr(name, '/') || *opts) pg_set(a, all, lowdup(a, name), pg_keyword_options(a, opts));
    }
    pg_val *jobs = pg_arr(a), *options = pg_obj(a), *exc = pg_null(a);
    const char *method = NULL;
    for (uint32_t i = 0; i < all->n; i++) {
        const char *k = all->u.o[i].k;
        if (in(k, types)) { pg_push(a, jobs, pg_str(a, k)); pg_set(a, options, k, all->u.o[i].v); }
        if (!method && in(k, excited)) method = k;
    }
    if (method) {
        pg_val *set = pg_get(all, method), *ns = pg_get(set, "nstates"), *rt = pg_get(set, "root");
        exc = pg_obj(a);
        pg_set(a, exc, "method", pg_str(a, method));
        pg_set(a, exc, "states", pg_int(a, ns && *pg_s(ns) ? atol(pg_s(ns)) : 3));
        pg_set(a, exc, "root", pg_int(a, rt && *pg_s(rt) ? atol(pg_s(rt)) : 1));
    }
    if (!jobs->n) pg_push(a, jobs, pg_str(a, "sp"));
    pg_val *out = pg_obj(a);
    pg_set(a, out, "jobs", jobs);
    pg_set(a, out, "options", options);
    pg_set(a, out, "excited", exc);
    pg_set(a, out, "speed", pg_str(a, pg_speed_level(a, route)));
    return out;
}
pg_val *pg_input_routes(pg_arena *a, const char *text) {
    pg_val *out = pg_arr(a);
    const char *sec = text, *end = text + strlen(text);
    while (sec <= end) {
        const char *next = strstr(sec, "--Link1--");
        size_t n = next ? (size_t)(next - sec) : (size_t)(end - sec);
        pg_text t = pg_index(a, sec, n);
        for (size_t i = 0; i < t.nl; i++) {
            pg_span l = pg_strip(pg_line(&t, i).s, pg_line(&t, i).n);
            if (!l.n || *l.s != '#') continue;
            char *r = pg_alloc(a, n + t.nl + 2), *q = r;
            for (size_t k = i; k < t.nl; k++) {
                pg_span m = pg_strip(pg_line(&t, k).s, pg_line(&t, k).n);
                if (!m.n) break;
                if (q > r) *q++ = ' ';
                memcpy(q, m.s, m.n); q += m.n;
            }
            pg_push(a, out, pg_str(a, r));
            break;
        }
        if (!next) break;
        sec = next + 9;
    }
    return out;
}
static int asks(pg_val *names, const char *option, size_t shortest) {
    for (uint32_t i = 0; i < names->n; i++) {
        const char *n = names->u.o[i].k;
        if (strlen(n) >= shortest && !strncmp(option, n, strlen(n))) return 1;
    }
    return 0;
}
static void names_of(pg_arena *a, pg_val *set, const char *options) {
    pg_val *items = pg_split_items(a, pg_unwrap(a, options), " \t,");
    for (size_t i = 0; i < pg_len(items); i++) {
        const char *o = pg_s(pg_at(items, i));
        pg_span n = pg_strip(o, strcspn(o, "="));
        char *d = pg_dup(a, n.s, n.n);
        pg_lower(d);
        pg_set(a, set, d, pg_bool(a, 1));
    }
}
pg_val *pg_route_sections(pg_arena *a, const char *route) {
    pg_val *kw = pg_route_keywords(a, route), *opt = pg_obj(a), *geom = pg_obj(a);
    for (size_t i = 0; i < pg_len(kw); i++) {
        const char *name = pg_s(pg_at(pg_at(kw, i), 0));
        if (!strcasecmp(name, "opt")) names_of(a, opt, pg_s(pg_at(pg_at(kw, i), 1)));
        else if (!strcasecmp(name, "geom")) names_of(a, geom, pg_s(pg_at(pg_at(kw, i), 1)));
    }
    pg_val *both = pg_obj(a), *out = pg_obj(a);
    pg_merge(a, both, opt);
    pg_merge(a, both, geom);
    pg_set(a, out, "connectivity", pg_bool(a, asks(geom, "connectivity", 7) || asks(geom, "modconnectivity", 7)));
    pg_set(a, out, "read_optimize", pg_bool(a, asks(both, "readoptimize", 5) || asks(both, "readfreeze", 5) ||
                                                   pg_get(both, "rdopt") || pg_get(both, "rdfreeze")));
    pg_set(a, out, "modredundant", pg_bool(a, asks(both, "modredundant", 6)));
    pg_set(a, out, "structures", pg_int(a, pg_get(opt, "qst3") ? 3 : pg_get(opt, "qst2") ? 2 : 1));
    return out;
}
const char *pg_gic_mode(pg_arena *a, const char *route) {
    static const char *const keys[] = {"readallgic", "addgic", "gic", "gicold"};
    static const char *const modes[] = {"read-all", "add", "automatic", "old"};
    pg_val *kw = pg_route_keywords(a, route), *found = pg_obj(a);
    for (size_t i = 0; i < pg_len(kw); i++) {
        const char *name = pg_s(pg_at(pg_at(kw, i), 0));
        if (strcasecmp(name, "opt") && strcasecmp(name, "geom")) continue;
        pg_val *names = pg_obj(a);
        names_of(a, names, pg_s(pg_at(pg_at(kw, i), 1)));
        for (int k = 0; k < 4; k++) if (pg_get(names, keys[k])) pg_set(a, found, modes[k], pg_bool(a, 1));
        if (pg_get(names, "modredundant") && pg_get(names, "gic")) pg_set(a, found, "add", pg_bool(a, 1));
    }
    static const char *const order[] = {"read-all", "add", "old", "automatic"};
    for (int k = 0; k < 4; k++) if (pg_get(found, order[k])) return order[k];
    return NULL;
}
