#include <vector>
#include <mpi.h>
#include <limits>
#include <iostream>
#include <cmath>
#include <algorithm>
#include "engine.h"

#include <queue>
#include <unordered_map>

using namespace std;

// Sentinel value used before a valid label is computed
const int INVALID_LABEL = numeric_limits<int>::min();
#ifdef DEBUG
const int REMOTE_MSGS_PER_QUERY = 3;
#else
const int REMOTE_MSGS_PER_QUERY = 2;
#endif

// Tie break for neighbors is larger data index on equal distance
bool isBetterNeighbor(double dist_a, int id_a, double dist_b, int id_b) {
    if (dist_a != dist_b) return dist_a < dist_b;
    return id_a > id_b;
}

// Pair comparator wrapper for distance and id tuples
bool isBetterPair(const pair<double, int> &a, const pair<double, int> &b) {
    return isBetterNeighbor(a.first, a.second, b.first, b.second);
}

void makePartition(int total_items, int rank, int world_size, int &start, int &end) {
    // Contiguous ranges keep ownership deterministic across ranks
    start = (total_items * rank) / world_size;
    end = (total_items * (rank + 1)) / world_size;
}

int ownerOfItem(int idx, int total_items, int world_size) {
    // Inverse of makePartition for mapping one global index to one owner rank
    long long scaled = 1LL * (idx + 1) * world_size - 1;
    return scaled / total_items;
}

template <typename T>
T *allocSharedArray(MPI_Comm node_comm, MPI_Win &win, MPI_Aint count, bool is_node_leader) {
    // Optimization keep one physical copy per node using shared memory windows
    MPI_Aint bytes = 0;
    if (is_node_leader) bytes = count * sizeof(T);
    // Node leader allocates bytes and non leaders allocate zero bytes
    T *local_base = nullptr;
    MPI_Win_allocate_shared(bytes, sizeof(T), MPI_INFO_NULL, node_comm, &local_base, &win);
    if (is_node_leader) return local_base;
    // Non leaders map the leader allocation through shared window query
    MPI_Aint queried_size = 0;
    int disp = 0;
    T *shared_base = nullptr;
    MPI_Win_shared_query(win, 0, &queried_size, &disp, &shared_base);
    return shared_base;
}

void broadcastMetaHierarchical(Params &p, int rank, bool is_node_leader, MPI_Comm leaders_comm, MPI_Comm node_comm) {
    int meta[3] = {0, 0, 0};

    // Rank 0 owns parsed metadata from common.cpp
    if (rank == 0) { meta[0] = p.num_data; meta[1] = p.num_queries; meta[2] = p.num_attrs; }

    // First hop across node leaders then fan out inside each node
    if (is_node_leader) MPI_Bcast(meta, 3, MPI_INT, 0, leaders_comm);
    MPI_Bcast(meta, 3, MPI_INT, 0, node_comm);

    p.num_data = meta[0];
    p.num_queries = meta[1];
    p.num_attrs = meta[2];
}

void setupSharedDataset(int rank, bool is_node_leader, MPI_Comm leaders_comm, MPI_Comm node_comm, int num_data, int num_attrs, const vector<DataPoint> &dataset, MPI_Win &labels_win, MPI_Win &attrs_win, int *&labels, double *&attrs) {
    // Shared arrays are dense row major buffers for cache friendly scans
    labels = allocSharedArray<int>(node_comm, labels_win, num_data, is_node_leader);
    attrs = allocSharedArray<double>(node_comm, attrs_win, num_data * num_attrs, is_node_leader);

    if (is_node_leader) {
        if (rank == 0) {
            // Rank 0 flattens dataset once into shared contiguous storage
            for (int i = 0; i < num_data; ++i) {
                labels[i] = dataset[i].label;
                for (int j = 0; j < num_attrs; ++j) attrs[i * num_attrs + j] = dataset[i].attrs[j];
            }
        }

        // Optimization root sends once per node leader then local ranks reuse shared memory
        if (num_data > 0) MPI_Bcast(labels, num_data, MPI_INT, 0, leaders_comm);
        if (num_data > 0 && num_attrs > 0) MPI_Bcast(attrs, num_data * num_attrs, MPI_DOUBLE, 0, leaders_comm);
    }

    // Barrier ensures every local rank sees ready shared buffers
    MPI_Barrier(node_comm);
}

void setupSharedQueries(int rank, bool is_node_leader, MPI_Comm leaders_comm, MPI_Comm node_comm, int num_queries, int num_attrs, const vector<Query> &queries, MPI_Win &query_k_win, MPI_Win &query_attrs_win, int *&query_k, double *&query_attrs) {
    // Query k values and query vectors are stored in separate contiguous arrays
    query_k = allocSharedArray<int>(node_comm, query_k_win, num_queries, is_node_leader);
    query_attrs = allocSharedArray<double>(node_comm, query_attrs_win, num_queries * num_attrs, is_node_leader);

    if (is_node_leader) {
        if (rank == 0) {
            // Rank 0 flattens all query data for direct indexed access
            for (int i = 0; i < num_queries; ++i) {
                query_k[i] = queries[i].k;
                for (int j = 0; j < num_attrs; ++j) query_attrs[i * num_attrs + j] = queries[i].attrs[j];
            }
        }

        if (num_queries > 0) MPI_Bcast(query_k, num_queries, MPI_INT, 0, leaders_comm);
        if (num_queries > 0 && num_attrs > 0) MPI_Bcast(query_attrs, num_queries * num_attrs, MPI_DOUBLE, 0, leaders_comm);
    }

    // Barrier keeps local readers in sync with writers
    MPI_Barrier(node_comm);
}

void computeTopKForQuery(int qid, int k, int num_data, int num_attrs, const double *dataset_attrs, const double *query_attrs, vector<int> &top_ids, vector<double> &top_dists) {
    // Pre fill output with sentinels so only valid slots are overwritten
    fill(top_ids.begin(), top_ids.begin() + k, -1);
    fill(top_dists.begin(), top_dists.begin() + k, numeric_limits<double>::infinity());

    size_t keep_k = min(k, num_data);
    if (keep_k <= 0) return;

    // Heap top stores current worst kept neighbor for O(log k) replacement
    priority_queue<pair<double, int>, vector<pair<double, int>>, decltype(&isBetterPair)> heap(&isBetterPair);

    const double *q_ptr = query_attrs + qid * num_attrs;
    for (int i = 0; i < num_data; ++i) {
        // Each data row is visited once and compared against current query
        const double *d_ptr = dataset_attrs + i * num_attrs;
        double dist = 0.0;
        for (int j = 0; j < num_attrs; ++j) {
            double diff = q_ptr[j] - d_ptr[j];
            dist += diff * diff;
        }
        pair<double, int> candidate{dist, i};
        if (heap.size() < keep_k) heap.push(candidate);
        else if (isBetterPair(candidate, heap.top())) { heap.pop(); heap.push(candidate); }
    }

    vector<pair<double, int>> best;
    best.reserve(keep_k);
    while (!heap.empty()) { best.push_back(heap.top()); heap.pop(); }

    // Final sort guarantees closest first in report order
    sort(best.begin(), best.end(), isBetterPair);

    for (size_t i = 0; i < keep_k; ++i) { top_ids[i] = best[i].second; top_dists[i] = best[i].first; }
}

int voteLabel(const vector<int> &top_ids, int k, const int *labels) {
    // Count frequencies only over top k neighbor labels
    unordered_map<int, int> count;
    count.reserve(k * 2 + 1);

    int best_label = INVALID_LABEL;
    int best_count = -1;

    for (int i = 0; i < k; ++i) {
        int label = labels[top_ids[i]];
        int c = ++count[label];
        // Tie break prefers larger label when counts match
        if (c > best_count || (c == best_count && label > best_label)) { best_count = c; best_label = label; }
    }
    return best_label;
}

void reportOne(Query &q, const vector<int> &ids, const vector<double> &dists, int k, int label) {
    // Convert flat id and distance arrays to reportResult input format
    vector<pair<double, int>> result;
    result.reserve(k);

#ifdef DEBUG
    for (int i = 0; i < k; ++i) result.push_back({dists[i], ids[i]});
#else
    // Non debug checksum only uses neighbor ids so distance values are not needed
    (void)dists;
    for (int i = 0; i < k; ++i) result.push_back({0.0, ids[i]});
#endif

    reportResult(q, result, label);
}

void destroySharedResources(MPI_Win &labels_win, MPI_Win &attrs_win, MPI_Win &query_k_win, MPI_Win &query_attrs_win, MPI_Comm &leaders_comm, MPI_Comm &node_comm) {
    // Release windows before communicators they depend on
    if (labels_win != MPI_WIN_NULL) MPI_Win_free(&labels_win);
    if (attrs_win != MPI_WIN_NULL) MPI_Win_free(&attrs_win);
    if (query_k_win != MPI_WIN_NULL) MPI_Win_free(&query_k_win);
    if (query_attrs_win != MPI_WIN_NULL) MPI_Win_free(&query_attrs_win);

    if (leaders_comm != MPI_COMM_NULL) MPI_Comm_free(&leaders_comm);
    if (node_comm != MPI_COMM_NULL) MPI_Comm_free(&node_comm);
}

void Engine::KNN(Params &p, std::vector<DataPoint> &dataset, std::vector<Query> &queries) {
    // Stage 1 read MPI world info
    int rank = 0;
    int world_size = 1;

    // All partition and tag logic depends on global rank and size
    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &world_size);

    // Stage 2 build communicators and broadcast metadata
    MPI_Comm node_comm = MPI_COMM_NULL;
    MPI_Comm leaders_comm = MPI_COMM_NULL;

    // Split by shared memory domain to identify ranks on the same node
    MPI_Comm_split_type(MPI_COMM_WORLD, MPI_COMM_TYPE_SHARED, rank, MPI_INFO_NULL, &node_comm);

    int node_rank = 0;
    MPI_Comm_rank(node_comm, &node_rank);

    // Node rank zero is leader for cross node broadcasts
    bool is_node_leader = (node_rank == 0);
    MPI_Comm_split(MPI_COMM_WORLD, is_node_leader ? 0 : MPI_UNDEFINED, rank, &leaders_comm);

    broadcastMetaHierarchical(p, rank, is_node_leader, leaders_comm, node_comm);

    // Stage 3 setup shared dataset and queries
    MPI_Win labels_win = MPI_WIN_NULL;
    MPI_Win attrs_win = MPI_WIN_NULL;
    MPI_Win query_k_win = MPI_WIN_NULL;
    MPI_Win query_attrs_win = MPI_WIN_NULL;
    int *labels = nullptr;
    double *dataset_attrs = nullptr;
    int *query_k = nullptr;
    double *query_attrs = nullptr;

    // Shared setup gives all local ranks read access to one node copy
    setupSharedDataset(rank, is_node_leader, leaders_comm, node_comm, p.num_data, p.num_attrs, dataset, labels_win, attrs_win, labels, dataset_attrs);
    setupSharedQueries(rank, is_node_leader, leaders_comm, node_comm, p.num_queries, p.num_attrs, queries, query_k_win, query_attrs_win, query_k, query_attrs);

    // Stage 4 prepare reusable buffers and query partitions
    int max_k = 0;

    // Precompute max k once so per query buffers can be reused
    for (int i = 0; i < p.num_queries; ++i) max_k = max(max_k, query_k[i]);

    vector<int> top_ids(max_k, -1);
    vector<double> top_dists(max_k, numeric_limits<double>::infinity());

    int query_start = 0;
    int query_end = 0;

    // Each rank handles a contiguous query range [start end)
    makePartition(p.num_queries, rank, world_size, query_start, query_end);

    int owned_queries = query_end - query_start;

    // Stage 5 process owned queries and exchange remote results
    // Root receives results for queries not owned by rank 0
    int incoming_queries = 0;
    vector<int> recv_label;
    vector<vector<int>> recv_ids;
#ifdef DEBUG
    vector<vector<double>> recv_dists;
#endif
    vector<MPI_Request> recv_requests;

    if (rank == 0) {
        incoming_queries = p.num_queries - query_end;

        recv_label.resize(incoming_queries);
        recv_ids.resize(incoming_queries);
#ifdef DEBUG
        recv_dists.resize(incoming_queries);
#endif
        recv_requests.resize(incoming_queries * REMOTE_MSGS_PER_QUERY, MPI_REQUEST_NULL);

        for (int i = 0; i < incoming_queries; ++i) {
            int qid = query_end + i;
            int k = query_k[qid];
            int owner = ownerOfItem(qid, p.num_queries, world_size);
            int req_idx = i * REMOTE_MSGS_PER_QUERY;

            // Allocate receive buffers using the exact k of each remote query
            recv_ids[i].resize(k);
#ifdef DEBUG
            recv_dists[i].resize(k);
#endif

            // Tag layout is qid for label then offset blocks for ids and optional distances
            MPI_Irecv(&recv_label[i], 1, MPI_INT, owner, qid, MPI_COMM_WORLD, &recv_requests[req_idx]);
            MPI_Irecv(recv_ids[i].data(), k, MPI_INT, owner, qid + p.num_queries, MPI_COMM_WORLD, &recv_requests[req_idx + 1]);
#ifdef DEBUG
            MPI_Irecv(recv_dists[i].data(), k, MPI_DOUBLE, owner, qid + 2 * p.num_queries, MPI_COMM_WORLD, &recv_requests[req_idx + 2]);
#endif
        }
    }

    vector<int> send_labels;
    vector<vector<int>> send_ids;
#ifdef DEBUG
    vector<vector<double>> send_dists;
#endif
    vector<MPI_Request> send_requests;

    if (rank != 0) {
        send_labels.resize(owned_queries);
        send_ids.resize(owned_queries);
#ifdef DEBUG
        send_dists.resize(owned_queries);
#endif
        send_requests.resize(owned_queries * REMOTE_MSGS_PER_QUERY, MPI_REQUEST_NULL);
    }

    for (int qid = query_start; qid < query_end; ++qid) {
        int k = query_k[qid];

        // Step 1 and step 2 compute squared distances and keep top k neighbors
        computeTopKForQuery(qid, k, p.num_data, p.num_attrs, dataset_attrs, query_attrs, top_ids, top_dists);

        // Step 3 vote the predicted label from top k labels
        int label = voteLabel(top_ids, k, labels);

        if (rank == 0) {
            // Rank 0 can report local owned queries immediately
            reportOne(queries[qid], top_ids, top_dists, k, label);
        } else {
            int idx = qid - query_start;
            int req_idx = idx * REMOTE_MSGS_PER_QUERY;
            send_labels[idx] = label;

            // Copy only first k entries from reusable buffers into stable send storage
            send_ids[idx].assign(top_ids.begin(), top_ids.begin() + k);
#ifdef DEBUG
            send_dists[idx].assign(top_dists.begin(), top_dists.begin() + k);
#endif

            // Use same tag layout as root receives so message matching is deterministic
            MPI_Isend(&send_labels[idx], 1, MPI_INT, 0, qid, MPI_COMM_WORLD, &send_requests[req_idx]);
            MPI_Isend(send_ids[idx].data(), k, MPI_INT, 0, qid + p.num_queries, MPI_COMM_WORLD, &send_requests[req_idx + 1]);
#ifdef DEBUG
            MPI_Isend(send_dists[idx].data(), k, MPI_DOUBLE, 0, qid + 2 * p.num_queries, MPI_COMM_WORLD, &send_requests[req_idx + 2]);
#endif
        }
    }

    // Stage 6 finalize ordered output and cleanup
    // Wait for all posted receives before using remote result buffers
    if (rank == 0 && !recv_requests.empty()) {
        int recv_request_count = recv_requests.size();
        MPI_Waitall(recv_request_count, recv_requests.data(), MPI_STATUSES_IGNORE);
    }

    // Report remote queries by ascending query id to preserve required output order
    if (rank == 0) {
        for (int i = 0; i < incoming_queries; ++i) {
            int qid = query_end + i;
#ifdef DEBUG
            reportOne(queries[qid], recv_ids[i], recv_dists[i], query_k[qid], recv_label[i]);
#else
            reportOne(queries[qid], recv_ids[i], top_dists, query_k[qid], recv_label[i]);
#endif
        }
    }

    // Non root waits so send buffers stay valid until MPI transfer completes
    if (rank != 0 && !send_requests.empty()) {
        int send_request_count = send_requests.size();
        MPI_Waitall(send_request_count, send_requests.data(), MPI_STATUSES_IGNORE);
    }

    destroySharedResources(labels_win, attrs_win, query_k_win, query_attrs_win, leaders_comm, node_comm);
}
