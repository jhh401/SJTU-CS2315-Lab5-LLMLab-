// Build on little-endian hosts with g++ -O3 -std=c++17 bpe_merge.cpp -o bpe_merge
// Binary stdin: repeated uint32 byte length, uint32 count, UTF-8 bytes.
// Binary output: consecutive pairs of little-endian uint16 vocabulary IDs.
#include <cstdint>
#include <fstream>
#include <iostream>
#include <queue>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

using Id = uint16_t;
using Key = uint32_t;
using Count = uint64_t;
using namespace std;

Key pack(Id a, Id b) { return (Key(a) << 16) | b; }
Id left_id(Key k) { return k >> 16; }
Id right_id(Key k) { return Id(k); }

struct Word { uint32_t offset, size, weight; };
struct Occurrences {
    Count count = 0;
    vector<uint32_t> words;
    void add(uint32_t id, uint32_t weight) {
        count += weight;
        if (words.empty() || words.back() != id) words.push_back(id);
    }
};
struct Candidate { Count count; Key key; };
struct LowerPriority {
    const vector<string>& vocab;
    bool operator()(const Candidate& x, const Candidate& y) const {
        if (x.count != y.count) return x.count < y.count;
        auto& a = vocab[left_id(x.key)];
        auto& b = vocab[left_id(y.key)];
        if (a != b) return a < b;
        return vocab[right_id(x.key)] < vocab[right_id(y.key)];
    }
};

void read_counts(vector<Word>& words, vector<Id>& data) {
    unordered_map<string, uint32_t> counts;
    uint32_t size, weight;
    string text;
    while (cin.read(reinterpret_cast<char*>(&size), 4)) {
        text.resize(size);
        if (!cin.read(reinterpret_cast<char*>(&weight), 4) || !cin.read(text.data(), size))
            throw runtime_error("Truncated input");
        auto& freq = counts[text];
        if (freq > UINT32_MAX - weight) throw overflow_error("Word frequency overflow");
        freq += weight;
    }
    if (!cin.eof() || cin.gcount() != 0) throw runtime_error("Bad input");
    size_t bytes = 0;
    for (auto& p : counts) bytes += p.first.size();
    if (bytes >= UINT32_MAX) throw overflow_error("Word buffer too large");
    cerr << "distinct words " << counts.size() << " unique bytes " << bytes << endl;
    words.reserve(counts.size());
    data.reserve(bytes);
    for (auto& [word, freq] : counts) {
        words.push_back({uint32_t(data.size()), uint32_t(word.size()), freq});
        for (unsigned char c : word) data.push_back(c);
    }
}

int main(int argc, char** argv) try {
    if (argc < 3) throw runtime_error("Expected output, vocabulary size and optional count floor");
#ifdef _WIN32
    _setmode(_fileno(stdin), _O_BINARY);
#endif
    ios::sync_with_stdio(false);
    cin.tie(nullptr);
    ofstream out(argv[1], ios::binary);
    out.exceptions(ios::badbit | ios::failbit);
    int cap = stoi(argv[2]);
    if (cap < 257 || cap > 65536) throw runtime_error("Unsupported vocabulary size");
    // Old pairs can only lose occurrences. Abort instead of emitting an
    // approximate result if the count floor would ever affect the winner.
    Count floor = argc > 3 ? stoull(argv[3]) : 1;
    vector<string> vocab;
    for (int i = 0; i < 256; ++i) vocab.emplace_back(1, char(i));
    vocab.push_back("<|endoftext|>");
    vector<Word> words;
    vector<Id> data;
    read_counts(words, data);
    unordered_map<Key, Occurrences> index, fresh;
    priority_queue<Candidate, vector<Candidate>, LowerPriority> q(LowerPriority{vocab});
    auto publish = [&]() {
        for (auto& [key, item] : fresh) {
            if (item.count < floor) continue;
            q.push({item.count, key});
            index.emplace(key, move(item));
        }
        fresh.clear();
    };
    for (uint32_t i = 0; i < words.size(); ++i) {
        auto w = words[i];
        auto s = data.data() + w.offset;
        for (uint32_t j = 1; j < w.size; ++j)
            fresh[pack(s[j-1], s[j])].add(i, w.weight);
    }
    publish();
    Count last = 0;
    vector<Id> updated;
    while (int(vocab.size()) < cap) {
        if (q.empty()) throw runtime_error("Insufficient pairs; retry with a smaller count floor");
        auto c = q.top();
        q.pop();
        auto it = index.find(c.key);
        if (it->second.count < floor) { index.erase(it); continue; }
        if (it->second.count != c.count) {
            q.push({it->second.count, c.key});
            continue;
        }
        last = c.count;
        Id a = left_id(c.key), b = right_id(c.key), next = Id(vocab.size());
        out.write(reinterpret_cast<char*>(&a), 2);
        out.write(reinterpret_cast<char*>(&b), 2);
        vocab.push_back(vocab[a] + vocab[b]);
        auto affected = move(it->second.words);
        index.erase(it);
        // The word list may contain stale entries. Only remove edges
        // touching a replaced token, once each (also for overlapping pairs).
        for (auto id : affected) {
            Word& w = words[id];
            auto s = data.data() + w.offset;
            updated.clear();
            bool prev_merged = false, changed = false;
            auto decrease = [&](uint32_t j) {
                auto old = index.find(pack(s[j-1], s[j]));
                if (old != index.end()) {
                    if (old->second.count < w.weight) throw runtime_error("Invalid edge count");
                    old->second.count -= w.weight;
                }
            };
            for (uint32_t j = 0; j < w.size;) {
                bool hit = s[j] == a && j+1 < w.size && s[j+1] == b;
                if (j && (hit || prev_merged)) {
                    decrease(j);
                    fresh[pack(updated.back(), hit ? next : s[j])].add(id, w.weight);
                }
                updated.push_back(hit ? next : s[j]);
                changed |= hit;
                prev_merged = hit;
                j += hit ? 2 : 1;
            }
            if (changed) {
                copy(updated.begin(), updated.end(), s);
                w.size = uint32_t(updated.size());
            }
        }
        publish();
        if (vocab.size()%2000 == 0) cerr << "vocabulary " << vocab.size() << " frequency " << last << endl;
    }
    out.close();
    cerr << "last winning count " << last << endl;
    return 0;
} catch (const exception& e) {
    cerr << e.what() << endl;
    return 1;
}
