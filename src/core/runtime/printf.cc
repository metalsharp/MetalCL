// Prints what kernels wrote with printf.
#include "../../../include/metalcl/client.h"
#include "../compiler/compiler.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace mcl {
extern mcl_client g_client;

static float halfToFloat(uint16_t h) {
  __fp16 f;
  memcpy(&f, &h, 2);
  return f;
}

// One argument component, read as the conversion wants it.
static void number(std::string &out, const std::string &spec, const std::string &mod, char conv, const PrintfArg &a, uint64_t raw) {
  char buf[512];
  if (strchr("diouxXc", conv)) {
    std::string s = spec;
    bool sign = conv == 'd' || conv == 'i';
    uint64_t v = raw;
    // h and hh narrow what was promoted to int.
    unsigned bytes = std::min<unsigned>(a.elem_size, mod == "hh" ? 1 : mod == "h" ? 2 : 8);
    if (bytes < 8) v = sign ? (uint64_t)((int64_t)(raw << (64 - 8 * bytes)) >> (64 - 8 * bytes)) : raw & ((1ull << (8 * bytes)) - 1);
    if (conv == 'c') s += 'c', snprintf(buf, sizeof buf, s.c_str(), (int)v);
    else s += "ll", s += conv, snprintf(buf, sizeof buf, s.c_str(), (long long)v);
  } else {
    double v;
    if (a.kind != PrintfArg::Float) v = (double)(int64_t)raw;
    else if (a.elem_size == 8) memcpy(&v, &raw, 8);
    else if (a.elem_size == 2) v = halfToFloat((uint16_t)raw);
    else { float f; memcpy(&f, &raw, 4); v = f; }
    std::string s = spec;
    if (std::isnan(v)) v = std::fabs(v); // print "nan", not "-nan"
    s += conv;
    snprintf(buf, sizeof buf, s.c_str(), v);
  }
  out += buf;
}

static void format(std::string &out, const Program &p, const PrintfFormat &f, const uint32_t *w, const uint32_t *end) {
  size_t arg = 0;
  const char *s = f.format.c_str();
  while (*s) {
    if (*s != '%') { out += *s++; continue; }
    if (s[1] == '%') { out += '%', s += 2; continue; }
    const char *start = s++;
    while (*s && strchr("-+ #0", *s)) s++;
    while (*s && strchr("0123456789.", *s)) s++;
    std::string spec(start, s);
    if (*s == 'v') for (s++; *s >= '0' && *s <= '9'; s++) {}
    const char *m = s;
    while (*s && strchr("hlLjzt", *s)) s++;
    std::string mod(m, s);
    char conv = *s ? *s++ : 0;
    if (!conv) break;
    if (arg >= f.args.size()) return;
    const PrintfArg &a = f.args[arg++];
    if (a.kind == PrintfArg::String) {
      if (w >= end) return;
      const std::string &str = *w < p.strings.size() ? p.strings[*w] : f.format;
      w++;
      char buf[4096];
      spec += 's';
      snprintf(buf, sizeof buf, spec.c_str(), str.c_str());
      out += buf;
      continue;
    }
    for (uint32_t i = 0; i < a.count; i++) {
      uint32_t words = a.elem_size == 8 ? 2 : 1;
      if (w + words > end) return;
      uint64_t raw = w[0] | (words == 2 ? (uint64_t)w[1] << 32 : 0);
      w += words;
      if (i) out += ',';
      if (conv == 'p') { char b[32]; snprintf(b, sizeof b, "0x%llx", (unsigned long long)raw); out += b; }
      else if (conv == 's') out += "(null)"; // not a literal: the host cannot read it
      else number(out, spec, mod, conv, a, raw);
    }
  }
}

void printResults(const Program &p, const uint32_t *w, uint32_t count) {
  std::string out;
  for (uint32_t i = 0; i + 2 <= count && w[i] >= 2;) {
    uint32_t n = w[i], id = w[i + 1];
    if (i + n > count) break;
    if (id < p.printf_formats.size()) format(out, p, p.printf_formats[id], w + i + 2, w + i + n);
    i += n;
  }
  if (out.empty()) return;
  if (g_client.print) return g_client.print(out.data(), out.size());
  fwrite(out.data(), 1, out.size(), stdout);
  fflush(stdout);
}

} // namespace mcl
