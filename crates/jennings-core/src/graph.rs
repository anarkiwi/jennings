//! Directed graphs over dense node indices, condensed to their strongly connected components.
//!
//! [`Graph::new`] finds the components by Tarjan's algorithm without recursion and numbers them
//! sinks first: an edge between two components always runs from the higher number to the lower.
//! Ancestors are found by one traversal from all the seeds at once.

/// A graph's strongly connected components and the condensation between them.
#[derive(Clone, Debug, Default)]
pub struct Graph {
    comp: Vec<u32>,
    members_at: Vec<usize>,
    members: Vec<u32>,
    preds_at: Vec<usize>,
    preds: Vec<u32>,
    out_degree: Vec<u32>,
}

/// Compressed rows of `pairs` (`(row, column)`), each row's columns ascending and distinct.
fn rows_of(n: usize, mut pairs: Vec<(u32, u32)>) -> (Vec<usize>, Vec<u32>) {
    pairs.sort_unstable();
    pairs.dedup();
    let mut at = vec![0usize; n + 1];
    for &(r, _) in &pairs {
        at[r as usize + 1] += 1;
    }
    for i in 0..n {
        at[i + 1] += at[i];
    }
    (at, pairs.into_iter().map(|(_, c)| c).collect())
}

impl Graph {
    /// The graph of `edges` (`(src, dst)`) over nodes `0..n`; every node must be below `n`.
    pub fn new(n: usize, edges: &[(u32, u32)]) -> Graph {
        let (at, adj) = rows_of(n, edges.iter().filter(|(s, d)| s != d).copied().collect());
        let comp = tarjan(n, &at, &adj);
        let count = comp.iter().map(|&c| c as usize + 1).max().unwrap_or(0);
        let (members_at, members) = rows_of(
            count,
            comp.iter()
                .enumerate()
                .map(|(v, &c)| (c, v as u32))
                .collect(),
        );
        let mut across = Vec::new();
        for s in 0..n {
            for &d in &adj[at[s]..at[s + 1]] {
                let (cs, cd) = (comp[s], comp[d as usize]);
                if cs != cd {
                    across.push((cd, cs));
                }
            }
        }
        let (preds_at, preds) = rows_of(count, across);
        let mut out_degree = vec![0u32; count];
        for &p in &preds {
            out_degree[p as usize] += 1;
        }
        Graph {
            comp,
            members_at,
            members,
            preds_at,
            preds,
            out_degree,
        }
    }

    /// The number of components.
    pub fn len(&self) -> usize {
        self.out_degree.len()
    }

    /// Whether the graph has no nodes.
    pub fn is_empty(&self) -> bool {
        self.out_degree.is_empty()
    }

    /// The component of each node.
    pub fn components(&self) -> &[u32] {
        &self.comp
    }

    /// The nodes of component `c`, ascending.
    pub fn members(&self, c: usize) -> &[u32] {
        &self.members[self.members_at[c]..self.members_at[c + 1]]
    }

    /// The components with an edge into component `c`, ascending.
    pub fn predecessors(&self, c: usize) -> &[u32] {
        &self.preds[self.preds_at[c]..self.preds_at[c + 1]]
    }

    /// The components no edge leaves, ascending.
    pub fn sinks(&self) -> Vec<u32> {
        (0..self.len() as u32)
            .filter(|&c| self.out_degree[c as usize] == 0)
            .collect()
    }

    /// Per component, whether it is one of `seeds` or an ancestor of one.
    pub fn reach(&self, seeds: &[u32]) -> Vec<bool> {
        let mut seen = vec![false; self.len()];
        let mut todo = Vec::new();
        for &s in seeds {
            if !std::mem::replace(&mut seen[s as usize], true) {
                todo.push(s);
            }
        }
        while let Some(c) = todo.pop() {
            for &p in self.predecessors(c as usize) {
                if !std::mem::replace(&mut seen[p as usize], true) {
                    todo.push(p);
                }
            }
        }
        seen
    }

    /// The nodes of `seeds`' components and of their ancestors, ascending.
    pub fn closed(&self, seeds: &[u32]) -> Vec<u32> {
        let seen = self.reach(seeds);
        let mut out: Vec<u32> = (0..self.len())
            .filter(|&c| seen[c])
            .flat_map(|c| self.members(c).iter().copied())
            .collect();
        out.sort_unstable();
        out
    }

    /// The edges on the longest path between components, 0 without components.
    pub fn longest(&self) -> usize {
        let mut depth = vec![0usize; self.len()];
        for c in (0..self.len()).rev() {
            for &p in self.predecessors(c) {
                depth[c] = depth[c].max(depth[p as usize] + 1);
            }
        }
        depth.into_iter().max().unwrap_or(0)
    }
}

/// The component of each node of the rows `at`/`adj`, numbered in the order Tarjan's algorithm
/// completes them.
fn tarjan(n: usize, at: &[usize], adj: &[u32]) -> Vec<u32> {
    const NONE: u32 = u32::MAX;
    let (mut index, mut low) = (vec![NONE; n], vec![0u32; n]);
    let mut comp = vec![NONE; n];
    let (mut stack, mut on) = (Vec::new(), vec![false; n]);
    let mut frames: Vec<(usize, usize)> = Vec::new();
    let (mut next, mut count) = (0u32, 0u32);
    for root in 0..n {
        if index[root] != NONE {
            continue;
        }
        index[root] = next;
        low[root] = next;
        next += 1;
        stack.push(root as u32);
        on[root] = true;
        frames.push((root, at[root]));
        while let Some(&(v, i)) = frames.last() {
            if i < at[v + 1] {
                frames.last_mut().expect("a frame").1 = i + 1;
                let w = adj[i] as usize;
                if index[w] == NONE {
                    index[w] = next;
                    low[w] = next;
                    next += 1;
                    stack.push(w as u32);
                    on[w] = true;
                    frames.push((w, at[w]));
                } else if on[w] {
                    low[v] = low[v].min(index[w]);
                }
                continue;
            }
            frames.pop();
            if let Some(&(u, _)) = frames.last() {
                low[u] = low[u].min(low[v]);
            }
            if low[v] == index[v] {
                while let Some(w) = stack.pop() {
                    on[w as usize] = false;
                    comp[w as usize] = count;
                    if w as usize == v {
                        break;
                    }
                }
                count += 1;
            }
        }
    }
    comp
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Whether `b` is reachable from `a`, by a plain search.
    fn path(n: usize, edges: &[(u32, u32)], a: u32, b: u32) -> bool {
        let mut seen = vec![false; n];
        let mut todo = vec![a];
        seen[a as usize] = true;
        while let Some(v) = todo.pop() {
            if v == b {
                return true;
            }
            for &(s, d) in edges {
                if s == v && !seen[d as usize] {
                    seen[d as usize] = true;
                    todo.push(d);
                }
            }
        }
        false
    }

    fn random(seed: u64, n: usize, m: usize) -> Vec<(u32, u32)> {
        let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
        let mut draw = |k: usize| {
            x ^= x << 13;
            x ^= x >> 7;
            x ^= x << 17;
            (x % k as u64) as u32
        };
        (0..m).map(|_| (draw(n), draw(n))).collect()
    }

    #[test]
    fn components_are_the_classes_of_mutual_reachability() {
        for seed in 1..40 {
            let n = 1 + seed as usize % 17;
            let edges = random(seed, n, seed as usize % 31);
            let g = Graph::new(n, &edges);
            for a in 0..n as u32 {
                for b in 0..n as u32 {
                    let same = g.components()[a as usize] == g.components()[b as usize];
                    let mutual = path(n, &edges, a, b) && path(n, &edges, b, a);
                    assert_eq!(same, mutual, "seed {seed}: {a} {b}");
                }
            }
            for &(s, d) in &edges {
                let (cs, cd) = (g.components()[s as usize], g.components()[d as usize]);
                assert!(cs >= cd, "edges run sinks-last: seed {seed}");
            }
            for c in 0..g.len() {
                let up: Vec<u32> = g.closed(&[c as u32]);
                let want: Vec<u32> = (0..n as u32)
                    .filter(|&v| path(n, &edges, v, g.members(c)[0]))
                    .collect();
                assert_eq!(up, want, "seed {seed}");
            }
        }
    }

    #[test]
    fn sinks_and_the_longest_path_of_a_chain_with_a_cycle() {
        let g = Graph::new(5, &[(0, 1), (1, 2), (2, 1), (2, 3), (4, 4)]);
        assert_eq!(g.len(), 4);
        assert_eq!(g.longest(), 2);
        let sinks: Vec<Vec<u32>> = g
            .sinks()
            .iter()
            .map(|&c| g.members(c as usize).to_vec())
            .collect();
        assert_eq!(sinks, vec![vec![3], vec![4]]);
        let c = g.components()[1] as usize;
        assert_eq!(g.members(c), &[1, 2]);
        assert_eq!(g.predecessors(c), &[g.components()[0]]);
        assert!(Graph::new(0, &[]).is_empty() && Graph::new(0, &[]).longest() == 0);
    }
}
