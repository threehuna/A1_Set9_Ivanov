#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <random>
#include <string>
#include <vector>

using namespace std;

struct Metrics {
    long long charComparisons = 0;
};

struct LcpResult {
    int cmp;
    size_t lcp;
};

static int compareStrings(const string& a, const string& b, Metrics& m) {
    const size_t lim = min(a.size(), b.size());

    for (size_t i = 0; i < lim; ++i) {
        ++m.charComparisons;
        if (a[i] < b[i]) return -1;
        if (a[i] > b[i]) return 1;
    }

    if (a.size() < b.size()) return -1;
    if (a.size() > b.size()) return 1;
    return 0;
}

static LcpResult lcpCompare(const string& a, const string& b, size_t k, Metrics& m) {
    const size_t lim = min(a.size(), b.size());

    while (k < lim) {
        ++m.charComparisons;
        if (a[k] < b[k]) return {-1, k};
        if (a[k] > b[k]) return {1, k};
        ++k;
    }

    if (a.size() < b.size()) return {-1, k};
    if (a.size() > b.size()) return {1, k};
    return {0, k};
}

class StringGenerator {
public:
    static constexpr int MIN_LEN = 10;
    static constexpr int MAX_LEN = 200;

    const string alphabet =
        "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        "abcdefghijklmnopqrstuvwxyz"
        "0123456789"
        "!@#%:;^&*()-";

    explicit StringGenerator(uint32_t seed = 42) : rng(seed) {}

    vector<string> randomArray(size_t n) {
        vector<string> a;
        a.reserve(n);

        uniform_int_distribution<int> lenDist(MIN_LEN, MAX_LEN);
        uniform_int_distribution<int> charDist(0, static_cast<int>(alphabet.size()) - 1);

        for (size_t i = 0; i < n; ++i) {
            int len = lenDist(rng);
            string s;
            s.reserve(len);

            for (int j = 0; j < len; ++j) {
                s.push_back(alphabet[charDist(rng)]);
            }

            a.push_back(std::move(s));
        }

        return a;
    }

    vector<string> reversedArray(vector<string> base) {
        sort(base.begin(), base.end());
        reverse(base.begin(), base.end());
        return base;
    }

    vector<string> almostSortedArray(vector<string> base, int swapsCount = 90) {
        sort(base.begin(), base.end());
        if (base.empty()) return base;

        uniform_int_distribution<int> posDist(0, static_cast<int>(base.size()) - 1);

        for (int i = 0; i < swapsCount; ++i) {
            int x = posDist(rng);
            int y = posDist(rng);
            swap(base[x], base[y]);
        }

        return base;
    }

    vector<string> commonPrefixArray(size_t n, size_t prefixLen = 60) {
        vector<string> a = randomArray(n);
        string prefix(prefixLen, 'A');

        for (string& s : a) {
            s = prefix + s;
        }

        return a;
    }

private:
    mt19937 rng;
};

class StringSortTester {
public:
    explicit StringSortTester(string alphabet)
        : alphabet_(std::move(alphabet)) {}

    void standardQuickSort(vector<string>& a, Metrics& m) {
        if (!a.empty()) {
            standardQuickSort(a, 0, static_cast<int>(a.size()) - 1, m);
        }
    }

    void standardMergeSort(vector<string>& a, Metrics& m) {
        vector<string> tmp(a.size());
        standardMergeSort(a, tmp, 0, static_cast<int>(a.size()), m);
    }

    void stringQuickSort(vector<string>& a, Metrics& m) {
        if (!a.empty()) {
            stringQuickSort(a, 0, static_cast<int>(a.size()) - 1, 0, m);
        }
    }

    void stringMergeSort(vector<string>& a, Metrics& m) {
        vector<LcpItem> items;
        items.reserve(a.size());

        for (auto& s : a) {
            items.push_back({std::move(s), 0});
        }

        items = stringMergeSortItems(std::move(items), m);

        for (size_t i = 0; i < items.size(); ++i) {
            a[i] = std::move(items[i].s);
        }
    }

    void msdRadixSort(vector<string>& a, Metrics& m, bool switchToQuickSort) {
        vector<string> aux(a.size());

        if (!a.empty()) {
            msdRadixSort(a, aux, 0, static_cast<int>(a.size()) - 1, 0, m, switchToQuickSort);
        }
    }

    struct RunResult {
        string dataset;
        int n;
        string algorithm;
        double avgTimeUs;
        double avgCharComparisons;
        bool sortedOk;
    };

    vector<RunResult> runAll(const vector<pair<string, vector<string>>>& datasets,
                             const vector<int>& sizes,
                             int repeats) {
        vector<RunResult> out;

        for (const auto& [datasetName, fullData] : datasets) {
            for (int n : sizes) {
                vector<string> source(fullData.begin(), fullData.begin() + n);

                runOne(out, datasetName, n, "standard_quicksort", source, repeats,
                       [&](vector<string>& a, Metrics& m) { standardQuickSort(a, m); });

                runOne(out, datasetName, n, "standard_mergesort", source, repeats,
                       [&](vector<string>& a, Metrics& m) { standardMergeSort(a, m); });

                runOne(out, datasetName, n, "string_quicksort", source, repeats,
                       [&](vector<string>& a, Metrics& m) { stringQuickSort(a, m); });

                runOne(out, datasetName, n, "string_mergesort_lcp", source, repeats,
                       [&](vector<string>& a, Metrics& m) { stringMergeSort(a, m); });

                runOne(out, datasetName, n, "msd_radix", source, repeats,
                       [&](vector<string>& a, Metrics& m) { msdRadixSort(a, m, false); });

                runOne(out, datasetName, n, "msd_radix_switch_sq", source, repeats,
                       [&](vector<string>& a, Metrics& m) { msdRadixSort(a, m, true); });
            }
        }

        return out;
    }

    static void writeCsv(const string& path, const vector<RunResult>& rows) {
        ofstream f(path);
        f << "dataset,n,algorithm,avg_time_us,avg_char_comparisons,sorted_ok\n";

        for (const auto& r : rows) {
            f << r.dataset << ','
              << r.n << ','
              << r.algorithm << ','
              << r.avgTimeUs << ','
              << r.avgCharComparisons << ','
              << (r.sortedOk ? "true" : "false") << '\n';
        }
    }

private:
    struct LcpItem {
        string s;
        size_t lcp;
    };

    string alphabet_;

    int charAt(const string& s, size_t d, Metrics* m = nullptr) const {
        if (d >= s.size()) return 0;

        if (m != nullptr) {
            ++m->charComparisons;
        }

        return static_cast<unsigned char>(s[d]) + 1;
    }

    int compareCharWithPivot(const string& s, size_t d, int pivot, Metrics& m) const {
        ++m.charComparisons;

        int c = charAt(s, d);

        if (c < pivot) return -1;
        if (c > pivot) return 1;
        return 0;
    }

    void standardQuickSort(vector<string>& a, int lo, int hi, Metrics& m) {
        int i = lo;
        int j = hi;
        const string pivot = a[lo + (hi - lo) / 2];

        while (i <= j) {
            while (compareStrings(a[i], pivot, m) < 0) ++i;
            while (compareStrings(a[j], pivot, m) > 0) --j;

            if (i <= j) {
                swap(a[i], a[j]);
                ++i;
                --j;
            }
        }

        if (lo < j) standardQuickSort(a, lo, j, m);
        if (i < hi) standardQuickSort(a, i, hi, m);
    }

    void standardMergeSort(vector<string>& a, vector<string>& tmp, int l, int r, Metrics& m) {
        if (r - l <= 1) return;

        int mid = l + (r - l) / 2;

        standardMergeSort(a, tmp, l, mid, m);
        standardMergeSort(a, tmp, mid, r, m);

        int i = l;
        int j = mid;
        int k = l;

        while (i < mid && j < r) {
            if (compareStrings(a[i], a[j], m) <= 0) {
                tmp[k++] = std::move(a[i++]);
            } else {
                tmp[k++] = std::move(a[j++]);
            }
        }

        while (i < mid) tmp[k++] = std::move(a[i++]);
        while (j < r) tmp[k++] = std::move(a[j++]);

        for (int x = l; x < r; ++x) {
            a[x] = std::move(tmp[x]);
        }
    }

    void stringQuickSort(vector<string>& a, int lo, int hi, size_t d, Metrics& m) {
        if (lo >= hi) return;

        int lt = lo;
        int gt = hi;
        int pivot = charAt(a[lo + (hi - lo) / 2], d);
        int i = lo;

        while (i <= gt) {
            int cmp = compareCharWithPivot(a[i], d, pivot, m);

            if (cmp < 0) {
                swap(a[lt++], a[i++]);
            } else if (cmp > 0) {
                swap(a[i], a[gt--]);
            } else {
                ++i;
            }
        }

        stringQuickSort(a, lo, lt - 1, d, m);
        if (pivot != 0) {
            stringQuickSort(a, lt, gt, d + 1, m);
        }
        stringQuickSort(a, gt + 1, hi, d, m);
    }

    vector<LcpItem> stringMergeSortItems(vector<LcpItem> a, Metrics& m) {
        if (a.size() <= 1) {
            if (!a.empty()) {
                a[0].lcp = 0;
            }
            return a;
        }

        size_t mid = a.size() / 2;

        vector<LcpItem> left(a.begin(), a.begin() + mid);
        vector<LcpItem> right(a.begin() + mid, a.end());

        left = stringMergeSortItems(std::move(left), m);
        right = stringMergeSortItems(std::move(right), m);

        return stringMerge(std::move(left), std::move(right), m);
    }

    vector<LcpItem> stringMerge(vector<LcpItem> p, vector<LcpItem> q, Metrics& m) {
        vector<LcpItem> r;
        r.reserve(p.size() + q.size());

        size_t i = 0;
        size_t j = 0;

        while (i < p.size() && j < q.size()) {
            if (p[i].lcp > q[j].lcp) {
                r.push_back(std::move(p[i++]));
            } else if (p[i].lcp < q[j].lcp) {
                r.push_back(std::move(q[j++]));
            } else {
                LcpResult res = lcpCompare(p[i].s, q[j].s, p[i].lcp, m);

                if (res.cmp <= 0) {
                    r.push_back(std::move(p[i++]));
                    if (j < q.size()) {
                        q[j].lcp = res.lcp;
                    }
                } else {
                    r.push_back(std::move(q[j++]));
                    if (i < p.size()) {
                        p[i].lcp = res.lcp;
                    }
                }
            }
        }

        while (i < p.size()) {
            r.push_back(std::move(p[i++]));
        }

        while (j < q.size()) {
            r.push_back(std::move(q[j++]));
        }

        if (!r.empty()) {
            r[0].lcp = 0;
        }

        return r;
    }

    void msdRadixSort(vector<string>& a,
                      vector<string>& aux,
                      int lo,
                      int hi,
                      size_t d,
                      Metrics& m,
                      bool switchToQuickSort) {
        if (hi <= lo) return;

        const int R = 257;
        const int alphabetPower = static_cast<int>(alphabet_.size());

        if (switchToQuickSort && hi - lo + 1 < alphabetPower) {
            stringQuickSort(a, lo, hi, d, m);
            return;
        }

        vector<int> count(R + 1, 0);

        for (int i = lo; i <= hi; ++i) {
            ++count[charAt(a[i], d, &m) + 1];
        }

        for (int r = 0; r < R; ++r) {
            count[r + 1] += count[r];
        }

        vector<int> start = count;

        for (int i = lo; i <= hi; ++i) {
            int c = charAt(a[i], d, &m);
            aux[lo + count[c]++] = std::move(a[i]);
        }

        for (int i = lo; i <= hi; ++i) {
            a[i] = std::move(aux[i]);
        }

        for (int c = 1; c < R; ++c) {
            int bucketLo = lo + start[c];
            int bucketHi = lo + start[c + 1] - 1;

            if (bucketLo < bucketHi) {
                msdRadixSort(a, aux, bucketLo, bucketHi, d + 1, m, switchToQuickSort);
            }
        }
    }

    template <class SortFn>
    void runOne(vector<RunResult>& out,
                const string& dataset,
                int n,
                const string& algorithm,
                const vector<string>& source,
                int repeats,
                SortFn sortFn) {
        long long totalComparisons = 0;
        double totalTimeUs = 0.0;
        bool ok = true;

        for (int rep = 0; rep < repeats; ++rep) {
            vector<string> a = source;
            Metrics m;

            auto start = chrono::steady_clock::now();
            sortFn(a, m);
            auto finish = chrono::steady_clock::now();

            totalTimeUs += chrono::duration<double, micro>(finish - start).count();
            totalComparisons += m.charComparisons;
            ok = ok && is_sorted(a.begin(), a.end());
        }

        out.push_back({dataset,
                       n,
                       algorithm,
                       totalTimeUs / repeats,
                       static_cast<double>(totalComparisons) / repeats,
                       ok});
    }
};

int main() {
    const int maxN = 3000;
    const int repeats = 7;

    StringGenerator generator(20260524);

    if (generator.alphabet.size() != 74) {
        cerr << "Alphabet size must be 74, got " << generator.alphabet.size() << '\n';
        return 1;
    }

    vector<string> randomData = generator.randomArray(maxN);
    vector<string> reversedData = generator.reversedArray(randomData);
    vector<string> almostData = generator.almostSortedArray(randomData, 90);
    vector<string> prefixData = generator.commonPrefixArray(maxN, 60);

    vector<pair<string, vector<string>>> datasets = {
        {"random", randomData},
        {"reversed", reversedData},
        {"almost_sorted", almostData},
        {"common_prefix", prefixData}
    };

    vector<int> sizes;
    for (int n = 100; n <= maxN; n += 100) {
        sizes.push_back(n);
    }

    StringSortTester tester(generator.alphabet);
    auto rows = tester.runAll(datasets, sizes, repeats);
    StringSortTester::writeCsv("results.csv", rows);

    cerr << "Done. Results written to results.csv\n";
    return 0;
}
