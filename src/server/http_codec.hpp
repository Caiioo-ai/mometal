// HTTP/1.1 wire codec, security validation, CORS/auth checks, and non-blocking AsyncSseWriter.
#pragma once

#include "server.hpp"
#include "json.hpp"

#include <algorithm>
#include <arpa/inet.h>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <limits>
#include <mutex>
#include <poll.h>
#include <string>
#include <string_view>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace mi::server_detail {

constexpr size_t MAX_HEADER_BYTES = 256ull * 1024ull;
constexpr size_t MAX_BODY_BYTES   = 64ull * 1024ull * 1024ull;
constexpr size_t MAX_TRAILER_BYTES = 64ull * 1024ull;
constexpr int    MAX_ACTIVE_CONNS = 32;
constexpr int    MAX_IDLE_KEEPALIVE_CONNS = 64;
constexpr int    KEEPALIVE_IDLE_TIMEOUT_SEC = 30;
constexpr int    MAX_KEEPALIVE_REQUESTS = 100;
constexpr size_t MAX_IMAGES_PER_REQUEST = 128;

inline std::atomic<bool> g_shutdown_requested{false};

inline void handle_shutdown_signal(int) {
    g_shutdown_requested.store(true, std::memory_order_relaxed);
}

using SteadyClock = std::chrono::steady_clock;

inline ssize_t recv_some_interruptible(int fd, char* buf, size_t cap,
                                SteadyClock::time_point deadline,
                                bool& timed_out) {
    timed_out = false;
    while (true) {
        if (g_shutdown_requested.load(std::memory_order_relaxed)) {
            errno = EINTR;
            return -1;
        }
        auto now = SteadyClock::now();
        if (now >= deadline) {
            timed_out = true;
            errno = ETIMEDOUT;
            return -1;
        }
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, slice_ms);
        if (pr == 0) continue;
        if (pr < 0) {
            if (errno == EINTR) continue;
            return -1;
        }
        ssize_t n = recv(fd, buf, cap, MSG_DONTWAIT);
        if (n < 0) {
            if (errno == EINTR) continue;
            if (errno == EAGAIN || errno == EWOULDBLOCK) continue;
        }
        return n;
    }
}

inline bool is_client_disconnected(int fd, bool detect_fin = false) {
    if (fd < 0) return true;
    // Non-destructive poll() check: POLLERR/POLLHUP/POLLNVAL detect resets/broken pipes without
    // consuming SO_ERROR (which would race with AsyncSseWriter::send() on the same socket).
    // With detect_fin (non-streaming keep-alive requests, where the client does not half-close before
    // the response), a read-side FIN seen by recv(MSG_PEEK) == 0 also indicates client disconnect.
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = detect_fin ? static_cast<short>(POLLOUT | POLLIN) : static_cast<short>(POLLOUT);
    pfd.revents = 0;
    int pr = poll(&pfd, 1, 0);
    if (pr < 0) {
        return (errno != EINTR && errno != EAGAIN);
    }
    if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) {
        return true;
    }
    if (detect_fin && pr > 0 && (pfd.revents & POLLIN)) {
        char peek_byte = 0;
        ssize_t n = recv(fd, &peek_byte, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
        if (n < 0 && errno != EAGAIN && errno != EWOULDBLOCK && errno != EINTR) return true;
    }
    return false;
}

inline bool send_all_timeout(int fd, const char* data, size_t len, int max_wait_ms) {
    size_t sent = 0;
    const auto deadline = SteadyClock::now() + std::chrono::milliseconds(max_wait_ms);
    while (sent < len) {
        ssize_t n = send(fd, data + sent, len - sent, MSG_DONTWAIT);
        if (n > 0) {
            sent += static_cast<size_t>(n);
            continue;
        }
        if (n == 0) return false;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) return false;

        // The send buffer is full. Wait in slices of at most 250 ms so a shutdown request is seen promptly.
        if (g_shutdown_requested.load(std::memory_order_relaxed)) return false;
        auto now = SteadyClock::now();
        if (now >= deadline) return false;
        auto rem_ms = std::chrono::duration_cast<std::chrono::milliseconds>(deadline - now).count();
        int slice_ms = static_cast<int>(std::clamp<int64_t>(rem_ms, 1, 250));
        pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLOUT;
        pfd.revents = 0;
        int pr = poll(&pfd, 1, slice_ms);
        if (pr < 0) {
            if (errno == EINTR) continue;
            return false;
        }
        if (pr > 0 && (pfd.revents & (POLLERR | POLLHUP | POLLNVAL))) return false;
    }
    return true;
}

inline bool send_all(int fd, const char* data, size_t len) {
    return send_all_timeout(fd, data, len, 30000);
}

inline bool send_str(int fd, const std::string& s) {
    return send_all(fd, s.data(), s.size());
}

// Bounded asynchronous SSE socket writer. Enqueueing a delta under infer_mtx does not block on send().
// A stalled or slow client hits the 5 s write timeout or the 4 MiB queue cap, which marks the writer
// broken, so it cannot hold infer_mtx against other requests.
struct AsyncSseWriter {
    static constexpr size_t MAX_QUEUED_BYTES = 4ull * 1024ull * 1024ull;
    int fd = -1;
    std::mutex mtx;
    std::condition_variable cv;
    std::deque<std::string> queue;
    size_t queued_bytes = 0;
    bool closing = false;
    std::atomic<bool> broken{false};
    std::thread worker;

    void start(int client_fd) {
        if (worker.joinable() || client_fd < 0) return;
        fd = client_fd;
        worker = std::thread([this]() {
            while (true) {
                std::string chunk;
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() {
                        return !queue.empty() || closing || broken.load(std::memory_order_relaxed);
                    });
                    if (broken.load(std::memory_order_relaxed)) break;
                    if (queue.empty()) {
                        if (closing) break;
                        continue;
                    }
                    chunk = std::move(queue.front());
                    queue.pop_front();
                    while (!queue.empty() && chunk.size() < 65536u) {
                        chunk += queue.front();
                        queue.pop_front();
                    }
                    queued_bytes = (queued_bytes >= chunk.size()) ? (queued_bytes - chunk.size()) : 0u;
                }
                if (!chunk.empty() && !send_all_timeout(fd, chunk.data(), chunk.size(), 5000)) {
                    broken.store(true, std::memory_order_release);
                    break;
                }
            }
        });
    }

    bool enqueue(std::string data) {
        if (broken.load(std::memory_order_acquire)) return false;
        if (data.empty()) return true;
        if (!worker.joinable()) return false;
        {
            std::lock_guard<std::mutex> lk(mtx);
            if (closing || queued_bytes + data.size() > MAX_QUEUED_BYTES) {
                broken.store(true, std::memory_order_release);
                cv.notify_one();
                return false;
            }
            queued_bytes += data.size();
            queue.push_back(std::move(data));
        }
        cv.notify_one();
        return true;
    }

    bool ok() const noexcept { return !broken.load(std::memory_order_acquire); }

    void finish() {
        if (!worker.joinable()) return;
        {
            std::lock_guard<std::mutex> lk(mtx);
            closing = true;
        }
        cv.notify_one();
        worker.join();
    }

    ~AsyncSseWriter() { finish(); }
};

inline void drain_and_halfclose_on_error(int fd) {
    if (fd < 0) return;
    // Send FIN and drain the request bytes already buffered. Closing with unread data makes macOS send
    // RST, which can discard the 400/413/431 error body before the client reads it.
    shutdown(fd, SHUT_WR);
    char sink[4096];
    size_t drained = 0;
    while (drained < 65536) {
        ssize_t n = recv(fd, sink, sizeof(sink), MSG_DONTWAIT);
        if (n <= 0) break;
        drained += static_cast<size_t>(n);
    }
}

inline std::string make_openai_error_json(const std::string& msg, const char* type = "invalid_request_error",
                                          const char* code = nullptr) {
    Json::Object inner;
    inner["message"] = msg;
    inner["type"] = type;
    if (code != nullptr && code[0] != '\0') inner["code"] = code;
    else inner["code"] = nullptr;
    Json::Object wrap;
    wrap["error"] = std::move(inner);
    return Json(std::move(wrap)).dump();
}

inline std::string make_anthropic_error_json(const std::string& msg, const char* type = "invalid_request_error") {
    Json::Object inner;
    inner["type"] = type;
    inner["message"] = msg;
    Json::Object wrap;
    wrap["type"] = "error";
    wrap["error"] = std::move(inner);
    return Json(std::move(wrap)).dump();
}

// Response header lines for an allowed origin; empty when the request needs none.
inline std::string cors_header_lines(const std::string& cors_origin) {
    if (cors_origin.empty()) return {};
    std::string out = "Access-Control-Allow-Origin: " + cors_origin + "\r\n";
    if (cors_origin != "*") out += "Vary: Origin\r\n";
    return out;
}

inline bool send_json_response(int fd, int status, const std::string& status_text, const std::string& body,
                        const std::string& cors_origin = {}, bool head_only = false, int timeout_ms = 30000,
                        bool keep_alive = false) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << status << " " << status_text << "\r\n"
        << "Content-Type: application/json\r\n";
    oss << cors_header_lines(cors_origin);
    oss << "Content-Length: " << body.size() << "\r\n";
    if (keep_alive) {
        oss << "Connection: keep-alive\r\n"
            << "Keep-Alive: timeout=" << KEEPALIVE_IDLE_TIMEOUT_SEC
            << ", max=" << MAX_KEEPALIVE_REQUESTS << "\r\n\r\n";
    } else {
        oss << "Connection: close\r\n\r\n";
    }
    if (!head_only) {
        oss << body;
    }
    std::string wire = oss.str();
    return send_all_timeout(fd, wire.data(), wire.size(), timeout_ms);
}

// Sends an error in the format of the API the request came in on.
inline void send_error_response(int fd, bool is_anthropic, int status, const char* status_text, const char* anth_type,
                         const std::string& msg, const std::string& cors, bool keep_alive = false,
                         const char* oai_code = nullptr) {
    if (is_anthropic) {
        send_json_response(fd, status, status_text, make_anthropic_error_json(msg, anth_type), cors,
                           /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    } else {
        const char* oai_type = (status >= 500) ? "server_error" : "invalid_request_error";
        send_json_response(fd, status, status_text, make_openai_error_json(msg, oai_type, oai_code), cors,
                           /*head_only=*/false, /*timeout_ms=*/30000, keep_alive);
    }
}

inline std::string trim_ows(std::string_view sv) {
    size_t a = 0;
    while (a < sv.size() && (sv[a] == ' ' || sv[a] == '\t')) ++a;
    size_t b = sv.size();
    while (b > a && (sv[b - 1] == ' ' || sv[b - 1] == '\t')) --b;
    return std::string(sv.substr(a, b - a));
}

inline bool is_valid_http_token_char(unsigned char c) {
    if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9')) return true;
    switch (c) {
        case '!': case '#': case '$': case '%': case '&': case '\'': case '*':
        case '+': case '-': case '.': case '^': case '_': case '`': case '|': case '~':
            return true;
        default:
            return false;
    }
}

inline std::string to_lower_ascii(std::string s) {
    for (char& c : s) c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline bool parse_strict_u64_dec(const std::string& s, size_t& out) {
    if (s.empty()) return false;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
    }
    errno = 0;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &ep, 10);
    if (errno == ERANGE || ep != s.c_str() + s.size()) return false;
    out = static_cast<size_t>(v);
    return true;
}

inline bool parse_strict_chunk_hex(std::string_view line, size_t& out) {
    // Reject whitespace before the chunk size and any CR, LF or control character in the line, chunk
    // extensions included (RFC 9112 §7.1.1). Accepting them allows request smuggling.
    if (line.empty() || line[0] == ' ' || line[0] == '\t') return false;
    for (unsigned char c : line) {
        if ((c < 0x20u && c != '\t') || c == 0x7Fu) return false;
    }
    // Strip an optional chunk extension ";...". Whitespace is allowed only right before the ';'.
    size_t semi = line.find(';');
    if (semi != std::string_view::npos) {
        line = line.substr(0, semi);
        while (!line.empty() && (line.back() == ' ' || line.back() == '\t')) line.remove_suffix(1);
    }
    if (line.empty()) return false;
    std::string s(line);
    for (unsigned char c : s) {
        bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
        if (!ok) return false;
    }
    errno = 0;
    char* ep = nullptr;
    unsigned long long v = std::strtoull(s.c_str(), &ep, 16);
    if (errno == ERANGE || ep != s.c_str() + s.size()) return false;
    out = static_cast<size_t>(v);
    return true;
}

// Request headers the server acts on, beyond message framing.
struct RequestHeaders {
    std::string origin;
    std::string host;
    std::string authorization;
    std::string x_api_key;
    std::string cors_request_headers;
};

// Parses an HTTP authority ("host[:port]" or "[ipv6][:port]") strictly, rejecting userinfo, path,
// query/fragment delimiters, whitespace/control chars, malformed IPv6 brackets, or invalid ports.
// On success, host_out is lowercased (an IPv6 literal keeps its brackets).
inline bool parse_authority_host(std::string_view authority, std::string& host_out) {
    host_out.clear();
    if (authority.empty()) return false;
    for (unsigned char c : authority) {
        if (c <= 0x20u || c == 0x7Fu || c == '@' || c == '/' || c == '?' || c == '#' || c == '\\') {
            return false;
        }
    }
    auto parse_port = [](std::string_view port_sv) -> bool {
        if (port_sv.empty() || port_sv.size() > 5) return false;
        unsigned int port = 0;
        for (unsigned char c : port_sv) {
            if (c < '0' || c > '9') return false;
            port = port * 10u + static_cast<unsigned int>(c - '0');
        }
        return port <= 65535u;
    };

    if (authority.front() == '[') {
        const size_t rb = authority.find(']');
        if (rb == std::string_view::npos || rb < 2) return false;
        const std::string inner(authority.substr(1, rb - 1));
        in6_addr a6{};
        if (inet_pton(AF_INET6, inner.c_str(), &a6) != 1) return false;
        const std::string_view rest = authority.substr(rb + 1);
        if (!rest.empty()) {
            if (rest.front() != ':' || !parse_port(rest.substr(1))) return false;
        }
        host_out = to_lower_ascii(std::string(authority.substr(0, rb + 1)));
        return true;
    }

    if (authority.find('[') != std::string_view::npos || authority.find(']') != std::string_view::npos) {
        return false;
    }
    const size_t colon = authority.find(':');
    std::string_view host_sv = authority;
    if (colon != std::string_view::npos) {
        if (authority.find(':', colon + 1) != std::string_view::npos) return false;
        if (!parse_port(authority.substr(colon + 1))) return false;
        host_sv = authority.substr(0, colon);
    }
    if (host_sv.empty()) return false;
    for (unsigned char c : host_sv) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '.' || c == '-' || c == '_';
        if (!ok) return false;
    }
    host_out = to_lower_ascii(std::string(host_sv));
    return true;
}

inline bool has_suffix(const std::string& s, std::string_view suffix) {
    return s.size() >= suffix.size() && s.compare(s.size() - suffix.size(), suffix.size(), suffix) == 0;
}

enum class HostKind { NAME, IP, LOOPBACK_IP };

inline HostKind classify_host(const std::string& host) {
    in_addr a4{};
    if (inet_pton(AF_INET, host.c_str(), &a4) == 1) {
        return ((ntohl(a4.s_addr) >> 24) == 127u) ? HostKind::LOOPBACK_IP : HostKind::IP;
    }
    in6_addr a6{};
    if (host.size() >= 2 && host.front() == '[' && host.back() == ']' &&
        inet_pton(AF_INET6, host.substr(1, host.size() - 2).c_str(), &a6) == 1) {
        return IN6_IS_ADDR_LOOPBACK(&a6) ? HostKind::LOOPBACK_IP : HostKind::IP;
    }
    return HostKind::NAME;
}

// A page served from this machine: http(s)://localhost, *.localhost, 127.x.x.x or [::1], any port.
inline bool is_local_web_origin(std::string_view origin) {
    const size_t sep = origin.find("://");
    if (sep == std::string_view::npos) return false;
    const std::string_view scheme = origin.substr(0, sep);
    if (scheme != "http" && scheme != "https") return false;
    std::string host;
    if (!parse_authority_host(origin.substr(sep + 3), host)) return false;
    return host == "localhost" || has_suffix(host, ".localhost") || classify_host(host) == HostKind::LOOPBACK_IP;
}

// Value for Access-Control-Allow-Origin, or empty when the origin may not call the server.
inline std::string allowed_cors_origin(const ServerConfig& cfg, const std::string& origin) {
    if (cfg.cors_origin == "*") return "*";
    if (origin.empty()) return {};
    if (origin == cfg.cors_origin || is_local_web_origin(origin)) return origin;
    return {};
}

// Sanitizes Access-Control-Request-Headers to a comma-separated list of valid HTTP header token names.
inline std::string sanitize_cors_request_headers(const std::string& raw) {
    if (raw.empty()) return {};
    std::string out;
    size_t start = 0;
    while (start <= raw.size()) {
        const size_t comma = raw.find(',', start);
        const std::string_view part = (comma == std::string::npos)
            ? std::string_view(raw).substr(start)
            : std::string_view(raw).substr(start, comma - start);
        std::string tok = trim_ows(part);
        if (!tok.empty()) {
            bool ok = true;
            for (unsigned char c : tok) {
                if (!is_valid_http_token_char(c)) {
                    ok = false;
                    break;
                }
            }
            if (ok) {
                if (!out.empty()) out += ", ";
                out += tok;
            }
        }
        if (comma == std::string::npos) break;
        start = comma + 1;
    }
    return out;
}

// DNS rebinding makes a browser send a foreign page's requests to 127.0.0.1 with that page's name in Host.
// A server bound to loopback therefore accepts only IP literals and names that cannot be registered publicly.
inline bool is_allowed_host_header(const ServerConfig& cfg, const std::string& host_header) {
    std::string bind_host;
    const std::string bind_raw = (!cfg.host.empty() && cfg.host.find(':') != std::string::npos && cfg.host.front() != '[')
        ? ("[" + cfg.host + "]") : cfg.host;
    if (!parse_authority_host(bind_raw, bind_host)) return true;
    if (bind_host != "localhost" && classify_host(bind_host) != HostKind::LOOPBACK_IP) return true;
    if (host_header.empty()) return true; // HTTP/1.1 missing Host is already rejected with 400 in read_http_headers.
    std::string host;
    if (!parse_authority_host(host_header, host)) return false;
    if (host == "localhost" || classify_host(host) != HostKind::NAME) return true;
    return has_suffix(host, ".localhost") || has_suffix(host, ".local") || has_suffix(host, ".internal");
}

inline bool constant_time_equal(std::string_view a, std::string_view b) {
    unsigned char diff = static_cast<unsigned char>(a.size() != b.size());
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ (b.empty() ? 0 : b[i % b.size()]));
    }
    return diff == 0;
}

inline bool has_valid_api_key(const ServerConfig& cfg, const RequestHeaders& hdr) {
    if (cfg.api_key.empty()) return true;
    if (constant_time_equal(hdr.x_api_key, cfg.api_key)) return true;
    constexpr std::string_view bearer = "bearer ";
    if (hdr.authorization.size() <= bearer.size() ||
        to_lower_ascii(hdr.authorization.substr(0, bearer.size())) != bearer) {
        return false;
    }
    return constant_time_equal(trim_ows(std::string_view(hdr.authorization).substr(bearer.size())), cfg.api_key);
}

struct HttpBodyState {
    std::string initial_bytes;
    size_t content_len = 0;
    bool chunked = false;
    bool expect_100 = false;
    bool is_http11 = false;
    SteadyClock::time_point body_deadline{};
};

inline bool read_http_headers(int fd, std::string& rx_carry, std::string& method, std::string& path,
                       RequestHeaders& req_hdr, HttpBodyState& body_st, int& err_status, std::string& err_msg,
                       bool& client_keep_alive, int header_timeout_ms = 15000, bool* out_clean_eof = nullptr) {
    req_hdr = RequestHeaders{};
    body_st = HttpBodyState{};
    err_status = 0;
    err_msg.clear();
    method.clear();
    path.clear();
    client_keep_alive = false;
    if (out_clean_eof) *out_clean_eof = false;

    const auto hdr_deadline = SteadyClock::now() + std::chrono::milliseconds(header_timeout_ms);
    body_st.body_deadline = SteadyClock::now() + std::chrono::seconds(120);
    bool timed_out = false;

    std::string buf;
    buf.swap(rx_carry);
    std::vector<char> tmp(65536);
    size_t hdr_end = buf.find("\r\n\r\n");
    auto check_bare_crlf = [&](size_t scan_start) -> bool {
        for (size_t k = scan_start; k < buf.size(); ++k) {
            if (buf[k] == '\n' && (k == 0 || buf[k - 1] != '\r')) {
                err_status = 400;
                err_msg = "Bare LF in HTTP request header";
                return false;
            }
            if (buf[k] == '\r' && k + 1 < buf.size() && buf[k + 1] != '\n') {
                err_status = 400;
                err_msg = "Bare CR in HTTP request header";
                return false;
            }
        }
        return true;
    };
    if (hdr_end == std::string::npos && !buf.empty()) {
        if (!check_bare_crlf(0)) return false;
        if (buf.size() > MAX_HEADER_BYTES) {
            err_status = 431;
            err_msg = "Request header fields too large";
            return false;
        }
    }
    while (hdr_end == std::string::npos) {
        ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), hdr_deadline, timed_out);
        if (n <= 0) {
            if (n == 0 && buf.empty() && out_clean_eof) {
                *out_clean_eof = true;
            } else if (timed_out) {
                if (!buf.empty()) {
                    err_status = 408;
                    err_msg = "Request header timeout";
                } else if (out_clean_eof) {
                    *out_clean_eof = true;
                }
            }
            return false;
        }
        const size_t prev_len = buf.size();
        const size_t search_from = (prev_len >= 3) ? (prev_len - 3) : 0;
        buf.append(tmp.data(), static_cast<size_t>(n));
        hdr_end = buf.find("\r\n\r\n", search_from);
        if (hdr_end == std::string::npos) {
            const size_t scan_start = (prev_len > 0) ? (prev_len - 1) : 0;
            if (!check_bare_crlf(scan_start)) return false;
            if (buf.size() > MAX_HEADER_BYTES) {
                err_status = 431;
                err_msg = "Request header fields too large";
                return false;
            }
        }
    }
    if (hdr_end > MAX_HEADER_BYTES) {
        err_status = 431;
        err_msg = "Request header fields too large";
        return false;
    }

    std::string_view hdrs(buf.data(), hdr_end);
    size_t first_nl = hdrs.find("\r\n");
    std::string_view req_line = (first_nl == std::string_view::npos) ? hdrs : hdrs.substr(0, first_nl);
    if (req_line.find('\r') != std::string_view::npos || req_line.find('\n') != std::string_view::npos) {
        err_status = 400;
        err_msg = "Malformed HTTP request line";
        return false;
    }
    const size_t sp1 = req_line.find(' ');
    const size_t sp2 = (sp1 != std::string_view::npos) ? req_line.find(' ', sp1 + 1) : std::string_view::npos;
    if (sp1 == std::string_view::npos || sp1 == 0 || sp2 == std::string_view::npos || sp2 == sp1 + 1 ||
        req_line.find(' ', sp2 + 1) != std::string_view::npos) {
        err_status = 400;
        err_msg = "Malformed HTTP request line";
        return false;
    }
    std::string_view method_sv = req_line.substr(0, sp1);
    std::string_view path_sv   = req_line.substr(sp1 + 1, sp2 - (sp1 + 1));
    std::string_view ver_sv    = req_line.substr(sp2 + 1);
    for (unsigned char c : method_sv) {
        if (!is_valid_http_token_char(c)) {
            err_status = 400;
            err_msg = "Invalid HTTP method";
            return false;
        }
    }
    for (unsigned char c : path_sv) {
        if (c <= 0x20u || c == 0x7Fu) {
            err_status = 400;
            err_msg = "Invalid HTTP request target";
            return false;
        }
    }
    if (ver_sv != "HTTP/1.1" && ver_sv != "HTTP/1.0") {
        err_status = 400;
        err_msg = "Unsupported or invalid HTTP version";
        return false;
    }
    const bool is_http11 = (ver_sv == "HTTP/1.1");
    method.assign(method_sv.data(), method_sv.size());
    path.assign(path_sv.data(), path_sv.size());

    bool has_content_len = false;
    bool has_transfer_enc = false;
    bool has_host = false;
    bool has_origin = false;
    size_t content_len = 0;
    bool chunked = false;
    bool expect_100 = false;
    bool saw_conn_close = false;
    bool saw_conn_keep_alive = false;

    if (first_nl != std::string_view::npos) {
        size_t pos = first_nl + 2;
        while (pos < hdrs.size()) {
            size_t nl = hdrs.find("\r\n", pos);
            std::string_view line = (nl == std::string_view::npos)
                ? hdrs.substr(pos) : hdrs.substr(pos, nl - pos);
            // Reject a bare CR or LF inside a header line; accepting one allows request smuggling.
            if (line.find('\r') != std::string_view::npos || line.find('\n') != std::string_view::npos) {
                err_status = 400;
                err_msg = "Bare CR or LF in HTTP header";
                return false;
            }
            size_t colon = line.find(':');
            if (colon == std::string_view::npos || colon == 0) {
                err_status = 400;
                err_msg = "Malformed HTTP header line";
                return false;
            }
            // Reject whitespace or other non-token characters in a header field name (RFC 9110 §5.1, §5.6.2).
            std::string_view raw_name = line.substr(0, colon);
            for (unsigned char c : raw_name) {
                if (!is_valid_http_token_char(c)) {
                    err_status = 400;
                    err_msg = "Invalid HTTP header name";
                    return false;
                }
            }
            std::string name = to_lower_ascii(std::string(raw_name));
            std::string val  = trim_ows(line.substr(colon + 1));
            for (unsigned char c : val) {
                if ((c < 0x20u && c != '\t') || c == 0x7Fu) {
                    err_status = 400;
                    err_msg = "Invalid control character in HTTP header value";
                    return false;
                }
            }
            if (name == "content-length") {
                size_t parsed_cl = 0;
                if (!parse_strict_u64_dec(val, parsed_cl)) {
                    err_status = 400;
                    err_msg = "Invalid Content-Length header";
                    return false;
                }
                if (has_content_len && parsed_cl != content_len) {
                    err_status = 400;
                    err_msg = "Conflicting Content-Length headers";
                    return false;
                }
                if (parsed_cl > MAX_BODY_BYTES) {
                    err_status = 413;
                    err_msg = "Request body too large";
                    return false;
                }
                has_content_len = true;
                content_len = parsed_cl;
            } else if (name == "transfer-encoding") {
                if (!is_http11) {
                    err_status = 400;
                    err_msg = "Transfer-Encoding is not permitted in HTTP/1.0";
                    return false;
                }
                if (has_transfer_enc || to_lower_ascii(val) != "chunked") {
                    err_status = 400;
                    err_msg = "Unsupported or invalid Transfer-Encoding header";
                    return false;
                }
                has_transfer_enc = true;
                chunked = true;
            } else if (name == "expect") {
                if (to_lower_ascii(val) == "100-continue") {
                    expect_100 = true;
                } else {
                    err_status = 417;
                    err_msg = "Unsupported Expect header";
                    return false;
                }
            } else if (name == "connection") {
                std::string lv = to_lower_ascii(val);
                size_t tok_start = 0;
                while (tok_start <= lv.size()) {
                    size_t comma = lv.find(',', tok_start);
                    std::string_view part = (comma == std::string::npos)
                        ? std::string_view(lv).substr(tok_start)
                        : std::string_view(lv).substr(tok_start, comma - tok_start);
                    std::string tok = trim_ows(part);
                    if (tok == "close") saw_conn_close = true;
                    else if (tok == "keep-alive") saw_conn_keep_alive = true;
                    if (comma == std::string::npos) break;
                    tok_start = comma + 1;
                }
            } else if (name == "origin") {
                if (has_origin) {
                    err_status = 400;
                    err_msg = "Duplicate Origin header";
                    return false;
                }
                has_origin = true;
                req_hdr.origin = val;
            } else if (name == "host") {
                if (has_host) {
                    err_status = 400;
                    err_msg = "Duplicate Host header";
                    return false;
                }
                has_host = true;
                req_hdr.host = val;
            } else if (name == "authorization") {
                req_hdr.authorization = val;
            } else if (name == "x-api-key") {
                req_hdr.x_api_key = val;
            } else if (name == "access-control-request-headers") {
                req_hdr.cors_request_headers = val;
            }
            if (nl == std::string_view::npos) break;
            pos = nl + 2;
        }
        if (has_transfer_enc && has_content_len) {
            err_status = 400;
            err_msg = "Conflicting Transfer-Encoding and Content-Length headers";
            return false;
        }
    }
    if (is_http11 && (!has_host || req_hdr.host.empty())) {
        err_status = 400;
        err_msg = "Missing Host header in HTTP/1.1 request";
        return false;
    }
    if (has_host && !req_hdr.host.empty()) {
        std::string parsed_host;
        if (!parse_authority_host(req_hdr.host, parsed_host)) {
            err_status = 400;
            err_msg = "Invalid Host header";
            return false;
        }
    }
    client_keep_alive = is_http11 ? !saw_conn_close : (saw_conn_keep_alive && !saw_conn_close);

    const size_t body_start = hdr_end + 4;
    body_st.initial_bytes.assign(buf.data() + body_start, buf.size() - body_start);
    body_st.content_len = content_len;
    body_st.chunked = chunked;
    body_st.expect_100 = expect_100;
    body_st.is_http11 = is_http11;
    return true;
}

inline bool read_http_body(int fd, HttpBodyState& body_st, std::string& body, std::string& rx_carry,
                    int& err_status, std::string& err_msg,
                    std::atomic<size_t>* inflight_bytes = nullptr,
                    size_t max_inflight_bytes = 0,
                    size_t* out_reserved_bytes = nullptr) {
    body.clear();
    err_status = 0;
    err_msg.clear();
    size_t reserved_here = 0;
    auto reserve_bytes = [&](size_t add) -> bool {
        if (!inflight_bytes || max_inflight_bytes == 0 || add == 0) return true;
        size_t cur = inflight_bytes->load(std::memory_order_relaxed);
        while (true) {
            if (cur > max_inflight_bytes || add > max_inflight_bytes - cur) {
                err_status = 503;
                err_msg = "Server busy: inflight request body memory limit exceeded";
                return false;
            }
            if (inflight_bytes->compare_exchange_weak(cur, cur + add,
                                                      std::memory_order_acq_rel, std::memory_order_relaxed)) {
                reserved_here += add;
                if (out_reserved_bytes) *out_reserved_bytes = reserved_here;
                return true;
            }
        }
    };

    const size_t initial_body = body_st.initial_bytes.size();
    if (body_st.expect_100 && body_st.is_http11) {
        const bool need_more = body_st.chunked ? (initial_body == 0) : (initial_body < body_st.content_len);
        if (need_more && !send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n")) return false;
    }

    bool timed_out = false;
    std::vector<char> tmp(65536);

    if (body_st.chunked) {
        constexpr size_t MAX_CHUNK_FRAMING_BYTES = 2ull * 1024ull * 1024ull;
        std::string raw = std::move(body_st.initial_bytes);
        body_st.initial_bytes.clear();
        size_t pos = 0;
        size_t framing_bytes = 0;
        while (true) {
            size_t line_end = std::string::npos;
            while ((line_end = raw.find("\r\n", pos)) == std::string::npos) {
                if (raw.size() - pos > 4096) {
                    err_status = 400;
                    err_msg = "Malformed chunk header";
                    return false;
                }
                ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_st.body_deadline, timed_out);
                if (n <= 0) {
                    if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                    return false;
                }
                raw.append(tmp.data(), static_cast<size_t>(n));
            }
            if (line_end - pos > 4096) {
                err_status = 400;
                err_msg = "Malformed chunk header";
                return false;
            }
            framing_bytes += (line_end - pos) + 2;
            if (framing_bytes > MAX_CHUNK_FRAMING_BYTES) {
                err_status = 413;
                err_msg = "Chunked framing overhead too large";
                return false;
            }
            size_t chunk_sz = 0;
            if (!parse_strict_chunk_hex(std::string_view(raw.data() + pos, line_end - pos), chunk_sz)) {
                err_status = 400;
                err_msg = "Invalid chunk size";
                return false;
            }
            pos = line_end + 2;
            if (chunk_sz == 0) {
                // Read the optional trailer headers and the final CRLF, so no unread data turns the close into RST.
                size_t trailer_bytes = 0;
                while (true) {
                    size_t tl_end = std::string::npos;
                    while ((tl_end = raw.find("\r\n", pos)) == std::string::npos) {
                        if (trailer_bytes + (raw.size() - pos) > MAX_TRAILER_BYTES) {
                            err_status = 400;
                            err_msg = "Chunked trailer too large";
                            return false;
                        }
                        ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_st.body_deadline, timed_out);
                        if (n <= 0) {
                            if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                            return false;
                        }
                        raw.append(tmp.data(), static_cast<size_t>(n));
                    }
                    if (tl_end == pos) {
                        pos += 2; // final empty line "\r\n"
                        break;
                    }
                    // Validate the trailer field: a token name, a colon, and no control characters in the value.
                    std::string_view tline(raw.data() + pos, tl_end - pos);
                    size_t tcolon = tline.find(':');
                    if (tcolon == std::string_view::npos || tcolon == 0) {
                        err_status = 400;
                        err_msg = "Malformed chunked trailer header";
                        return false;
                    }
                    for (unsigned char c : tline.substr(0, tcolon)) {
                        if (!is_valid_http_token_char(c)) {
                            err_status = 400;
                            err_msg = "Invalid chunked trailer header name";
                            return false;
                        }
                    }
                    for (unsigned char c : tline.substr(tcolon + 1)) {
                        if ((c < 0x20u && c != '\t') || c == 0x7Fu) {
                            err_status = 400;
                            err_msg = "Invalid control character in chunked trailer";
                            return false;
                        }
                    }
                    trailer_bytes += (tl_end - pos) + 2;
                    if (trailer_bytes > MAX_TRAILER_BYTES) {
                        err_status = 400;
                        err_msg = "Chunked trailer too large";
                        return false;
                    }
                    pos = tl_end + 2;
                }
                if (pos < raw.size()) {
                    rx_carry.assign(raw.data() + pos, raw.size() - pos);
                }
                return true;
            }
            if (chunk_sz > MAX_BODY_BYTES || body.size() > MAX_BODY_BYTES - chunk_sz) {
                err_status = 413;
                err_msg = "Chunked request body too large";
                return false;
            }
            if (!reserve_bytes(chunk_sz)) return false;
            // Append the chunk payload to `body` as it arrives, so `raw` does not hold a second copy of the body.
            const size_t avail_data = std::min(chunk_sz, raw.size() - pos);
            if (avail_data > 0) {
                body.append(raw, pos, avail_data);
                pos += avail_data;
            }
            size_t rem_data = chunk_sz - avail_data;
            if (rem_data > 0) {
                raw.clear();
                pos = 0;
                while (rem_data > 0) {
                    const size_t want = std::min(tmp.size(), rem_data);
                    ssize_t n = recv_some_interruptible(fd, tmp.data(), want, body_st.body_deadline, timed_out);
                    if (n <= 0) {
                        if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                        return false;
                    }
                    body.append(tmp.data(), static_cast<size_t>(n));
                    rem_data -= static_cast<size_t>(n);
                }
            }
            while (raw.size() - pos < 2) {
                ssize_t n = recv_some_interruptible(fd, tmp.data(), tmp.size(), body_st.body_deadline, timed_out);
                if (n <= 0) {
                    if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
                    return false;
                }
                raw.append(tmp.data(), static_cast<size_t>(n));
            }
            if (raw[pos] != '\r' || raw[pos + 1] != '\n') {
                err_status = 400;
                err_msg = "Missing CRLF after chunk payload";
                return false;
            }
            pos += 2;
            framing_bytes += 2;
            if (framing_bytes > MAX_CHUNK_FRAMING_BYTES) {
                err_status = 413;
                err_msg = "Chunked framing overhead too large";
                return false;
            }
            if (pos >= 65536) {
                raw.erase(0, pos);
                pos = 0;
            }
        }
    }

    if (body_st.content_len > MAX_BODY_BYTES) {
        err_status = 413;
        err_msg = "Request body too large";
        return false;
    }
    if (body_st.content_len > 0) {
        if (!reserve_bytes(body_st.content_len)) return false;
        // Reserve at most 256 KiB before the bytes arrive, so a Content-Length header alone cannot claim 64 MiB.
        body.reserve(std::min<size_t>(body_st.content_len, 262144u));
        const size_t copy_n = std::min(initial_body, body_st.content_len);
        body.assign(body_st.initial_bytes.data(), copy_n);
        if (initial_body > body_st.content_len) {
            rx_carry.assign(body_st.initial_bytes.data() + body_st.content_len,
                            initial_body - body_st.content_len);
        }
    } else if (initial_body > 0) {
        rx_carry = std::move(body_st.initial_bytes);
    }
    body_st.initial_bytes.clear();
    body_st.initial_bytes.shrink_to_fit();
    while (body.size() < body_st.content_len) {
        const size_t want = std::min(tmp.size(), body_st.content_len - body.size());
        ssize_t n = recv_some_interruptible(fd, tmp.data(), want, body_st.body_deadline, timed_out);
        if (n <= 0) {
            if (timed_out) { err_status = 408; err_msg = "Request body timeout"; }
            return false;
        }
        body.append(tmp.data(), static_cast<size_t>(n));
    }
    if (body.size() > body_st.content_len) body.resize(body_st.content_len);
    return true;
}

} // namespace mi::server_detail
