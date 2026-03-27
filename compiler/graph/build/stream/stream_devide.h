#include<bits/stdc++.h>
using namespace std;

const int INF = 0x3f3f3f3f;
const int MAX_NODE = 1e6;
struct Edge {
  int from, to, cap, flow;
  Edge(int u, int v, int c, int f) : from(u), to(v), cap(c), flow(f) {}
};

class Hopcroft_Karp {

public:
  Hopcroft_Karp(int Nnodes) {
    node_num = Nnodes;
    n = node_num * 2 + 2;
    s = 0;
    t = node_num * 2 + 1;
    edges.clear();
    for (int i = 0; i <= n; i++) {
      G[i].clear();
    }
    for (int i = 1; i <= node_num; i++) {
      add_edge(s, i, 1);
      add_edge(i + node_num, t, 1);
    }
  }

  void add_edge(int from, int to, int cap) {
    edges.push_back(Edge(from, to, cap, 0));
    edges.push_back(Edge(to, from, 0, 0));
    
    edge_num = edges.size();
    G[from].push_back(edge_num - 2);
    G[to].push_back(edge_num - 1);
  }

  bool BFS() {
    memset(vis, 0, sizeof(vis));
    queue<int> Q;
    dis[s] = 0;
    vis[s] = true;
    Q.push(s);
    while (!Q.empty()) {
      int x = Q.front(); Q.pop();
      for (int i = 0; i < (int)G[x].size(); i++) {
        Edge& e = edges[G[x][i]];
        if (!vis[e.to] && e.cap > e.flow) {
          vis[e.to] = true;
          dis[e.to] = dis[x] + 1;
          Q.push(e.to);
        }
      }
    }
    return vis[t];
  }

  int DFS(int x, int a) {
    if (x == t || a == 0) return a;
    int flow = 0, f;
    for (int& i = cur[x]; i < (int)G[x].size(); i++) {
      Edge& e = edges[G[x][i]];
      if (dis[x] + 1 == dis[e.to] && (f = DFS(e.to, min(a, e.cap - e.flow))) > 0) {
        e.flow += f;
        edges[G[x][i]^1].flow -= f;
        flow += f;
        a -= f;
        if (a == 0) break;
      }
    }
    return flow;
  }

  int min_stream() {
    int flow = 0;
    while (BFS()) {
      memset(cur, 0, sizeof(cur));
      flow += DFS(s, INF);
    }
    int to[MAX_NODE];
    int from[MAX_NODE];
    memset(to, 0, sizeof(to));
    memset(from, 0, sizeof(from));
    for (int i = 1; i <= node_num; i++) {
      for (int j = 0; j < (int)G[i].size(); j++) {
        Edge& e = edges[G[i][j]];
        if (e.flow == 1) {
          int nxt = e.to - node_num;
          if (nxt >= 1 && nxt <= node_num) {
            to[i] = nxt;
            from[nxt] = i;
          } 
          break;
        }
      }
    }
    route.clear();

    bool v[MAX_NODE] = {0};
    for (int i = 1; i <= node_num; i++) {
      if (from[i] == 0 && !v[i]) {
        int x = i;
        route.push_back({});
        while (x) {
          if (v[x]) break;
          route.back().push_back(x);
          v[x] = 1;
          x = to[x];
        }
      }
    }
    for (int i = 1; i <= node_num; i++) {
      if (!v[i]) {
        route.push_back({i});
        v[i] = 1;
      }
    }
    return node_num - flow;
  }

  vector<vector<int>> get_route() {
    return route;
  }

private:
  int node_num, n, edge_num, s, t;
  vector<Edge> edges;
  vector<int> G[MAX_NODE];
  bool vis[MAX_NODE] = {0};
  int dis[MAX_NODE] = {0};
  int cur[MAX_NODE] = {0};
  vector<vector<int>> route;
};