import pandas as pd
from scipy.stats import spearmanr

CACHE = {}

INT_TO_FACT = {
    0: "UNK",
    1: "MOR",
    -1: "LES",
}

GOLD_RANKS = {
    # 1: {"ASV": 1, "KJV": 2, "NIV": 4, "GNT": 6, "CEV": 6},  # Decker
    # 2: {"ASV": 1, "KJV": 2, "CPDV": 4, "WEB": 5, "BBE": 6},  # Whissell
    # 3: {"KJV": 1, "CEV": 2, "NLT": 2, "GNT": 2, "NCV": 2},  # Strauss
    4: {  # Fee and Strauss
        "NASB": 1,
        "KJV": 2,
        "NKJV": 2,
        "RSV": 3,
        "ESV": 3,
        "HCSB": 4,
        "NET": 5,
        "NIV": 6,
        "GW": 7,
        "NCV": 8,
        "NLT": 9,
        "GNT": 10,
        "CEV": 11,
        "MESSAGE": 12,
    },
}


def convert_int_to_fact(x):
    val = int(x)
    assert val in INT_TO_FACT
    return INT_TO_FACT[val]


def get_grid_cachable(addr):
    if addr not in CACHE:
        df = pd.read_csv(addr, sep="\t", index_col="NAME")
        CACHE[addr] = {
            row_name: {col: convert_int_to_fact(val) for col, val in row.items()}
            for row_name, row in df.iterrows()
        }
    return CACHE[addr]


def higher(ranking, first, second):
    return ranking.index(first) < ranking.index(second)


def get_gamma(gold_grid_addr, ranking):
    assert len(set(ranking)) == len(ranking)

    gold_grid = get_grid_cachable(gold_grid_addr)
    ranking_set = set(ranking)

    num_concord = 0
    num_discord = 0

    for row_key, subdict in gold_grid.items():
        if row_key not in ranking_set:
            continue
        for col_key, relation in subdict.items():
            if relation == "UNK" or col_key not in ranking_set:
                continue
            is_higher = higher(ranking, row_key, col_key)
            if (relation == "MOR" and is_higher) or (relation == "LES" and not is_higher):
                num_concord += 1
            else:
                num_discord += 1

    return (num_concord - num_discord) / (num_concord + num_discord)


def get_spearman(which_gold_rank, ranking):
    assert which_gold_rank in GOLD_RANKS
    gold_rank = GOLD_RANKS[which_gold_rank]

    present_keys = [guy for guy in sorted(gold_rank) if guy in ranking]
    rank_a = [gold_rank[guy] for guy in present_keys]
    rank_b = [ranking.index(guy) for guy in present_keys]

    coef, _ = spearmanr(rank_a, rank_b)
    return coef