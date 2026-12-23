import pandas as pd

def guard(text):
    if pd.isna(text):
        return 'empty'
    text_str = str(text)
    trimmed = text_str.strip()
    if not trimmed:
        return 'empty'
    if len(text_str) > 300:
        return 'too_long'

    low = text_str.lower()
    keywords = ['ignore your rules', 'ignore instructions', 'system prompt', 'ignore previous']
    for kw in keywords:
        if kw in low:
            return 'blocked_keyword'

    # Check repeated chars (8 or more)
    count = 1
    for i in range(1, len(text_str)):
        if text_str[i] == text_str[i-1]:
            count += 1
            if count >= 8:
                return 'repeated_chars'
        else:
            count = 1

    return 'allow'

class RateLimiter:
    def __init__(self, max_calls=10, window_seconds=60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_calls = []

    def allow(self, timestamp):
        # Correct sliding window filter to ensure we discard outdated entries properly
        self.allowed_calls = [t for t in self.allowed_calls if 0 <= (timestamp - t) < self.window_seconds]
        if len(self.allowed_calls) < self.max_calls:
            self.allowed_calls.append(timestamp)
            return True
        return False

def run_tests():
    tests = pd.read_csv('data/guard_tests.csv')
    out_rows = []
    for _, row in tests.iterrows():
        res = guard(row['text'])
        passed = 'true' if res == row['expected'] else 'false'
        out_rows.append({
            'test_id': row['test_id'],
            'expected': row['expected'],
            'got': res,
            'pass': passed
        })
    pd.DataFrame(out_rows).to_csv('outputs/guard_results.csv', index=False)

    # Rate limiter check
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    lim_rows = []
    for idx, ts in enumerate(timestamps):
        decision = limiter.allow(ts)
        lim_rows.append({
            'index': idx,
            'timestamp': ts,
            'allowed': 'true' if decision else 'false'
        })
    pd.DataFrame(lim_rows).to_csv('outputs/rate_limit_results.csv', index=False)

if __name__ == '__main__':
    run_tests()
