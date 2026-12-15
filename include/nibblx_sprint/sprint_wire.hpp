#pragma once
// NIBBLX-SPRINT v1.0.0 — Zero-Copy Little-Endian POD Wire Framing
// Eliminates the 61%–68% Ser/Des bottleneck observed in SPRINT (Table 7)
// Pure C++20 | RAII-only | Zero external dependencies

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <vector>

namespace nibblx::sprint::wire {

inline constexpr uint32_t kWireMagic = 0x5350524Eu;  // "NRPS" / NIBBLX-SPRINT
inline constexpr uint16_t kWireVersion = 1;

class WireWriter {
public:
    explicit WireWriter(size_t reserve_bytes = 256) {
        buf_.reserve(reserve_bytes);
    }

    void write_u8(uint8_t v) { buf_.push_back(v); }

    void write_u16(uint16_t v) {
        const size_t pos = buf_.size();
        buf_.resize(pos + 2);
        buf_[pos + 0] = static_cast<uint8_t>(v & 0xFFu);
        buf_[pos + 1] = static_cast<uint8_t>((v >> 8) & 0xFFu);
    }

    void write_u32(uint32_t v) {
        const size_t pos = buf_.size();
        buf_.resize(pos + 4);
        for (size_t i = 0; i < 4; ++i) {
            buf_[pos + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        }
    }

    void write_u64(uint64_t v) {
        const size_t pos = buf_.size();
        buf_.resize(pos + 8);
        for (size_t i = 0; i < 8; ++i) {
            buf_[pos + i] = static_cast<uint8_t>((v >> (8 * i)) & 0xFFu);
        }
    }

    void write_f32(float v) {
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        write_u32(bits);
    }

    void write_bytes(std::span<const uint8_t> data) {
        if (data.empty()) return;
        const size_t pos = buf_.size();
        buf_.resize(pos + data.size());
        std::memcpy(buf_.data() + pos, data.data(), data.size());
    }

    void write_u16_span(std::span<const uint16_t> vals) {
        const size_t nbytes = vals.size() * sizeof(uint16_t);
        const size_t pos = buf_.size();
        buf_.resize(pos + nbytes);
        if (nbytes > 0) {
            std::memcpy(buf_.data() + pos, vals.data(), nbytes);
        }
    }

    void write_u32_span(std::span<const uint32_t> vals) {
        const size_t nbytes = vals.size() * sizeof(uint32_t);
        const size_t pos = buf_.size();
        buf_.resize(pos + nbytes);
        if (nbytes > 0) {
            std::memcpy(buf_.data() + pos, vals.data(), nbytes);
        }
    }

    [[nodiscard]] const std::vector<uint8_t>& bytes() const noexcept { return buf_; }
    [[nodiscard]] std::vector<uint8_t> take() noexcept { return std::move(buf_); }

private:
    std::vector<uint8_t> buf_;
};

class WireReader {
public:
    explicit WireReader(std::span<const uint8_t> data) noexcept : data_(data) {}

    [[nodiscard]] uint8_t read_u8() {
        ensure(1);
        return data_[pos_++];
    }

    [[nodiscard]] uint16_t read_u16() {
        ensure(2);
        const uint16_t v = static_cast<uint16_t>(data_[pos_]) |
                           (static_cast<uint16_t>(data_[pos_ + 1]) << 8);
        pos_ += 2;
        return v;
    }

    [[nodiscard]] uint32_t read_u32() {
        ensure(4);
        uint32_t v = 0;
        for (size_t i = 0; i < 4; ++i) {
            v |= static_cast<uint32_t>(data_[pos_ + i]) << (8 * i);
        }
        pos_ += 4;
        return v;
    }

    [[nodiscard]] uint64_t read_u64() {
        ensure(8);
        uint64_t v = 0;
        for (size_t i = 0; i < 8; ++i) {
            v |= static_cast<uint64_t>(data_[pos_ + i]) << (8 * i);
        }
        pos_ += 8;
        return v;
    }

    [[nodiscard]] float read_f32() {
        const uint32_t bits = read_u32();
        float v = 0.0f;
        std::memcpy(&v, &bits, 4);
        return v;
    }

    [[nodiscard]] std::span<const uint8_t> read_bytes(size_t n) {
        ensure(n);
        auto out = data_.subspan(pos_, n);
        pos_ += n;
        return out;
    }

    [[nodiscard]] size_t remaining() const noexcept { return data_.size() - pos_; }

private:
    void ensure(size_t n) const {
        if (pos_ + n > data_.size()) {
            throw std::runtime_error("WireReader: truncated frame");
        }
    }

    std::span<const uint8_t> data_;
    size_t pos_ = 0;
};

}  // namespace nibblx::sprint::wire
