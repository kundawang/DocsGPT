import endpoints from './endpoints';

const KEY = '0123456789abcdef'.repeat(2);

describe('USER.SOURCE_CHUNK citation locator', () => {
  it('builds the legacy key-only URL when no locator is given', () => {
    const url = endpoints.USER.SOURCE_CHUNK('source-1', KEY);
    const params = new URLSearchParams(url.split('?')[1]);
    expect(url.split('?')[0]).toBe('/api/sources/source-1/chunk');
    expect(params.get('chunk_key')).toBe(KEY);
    expect(params.get('excerpt')).toBeNull();
    expect(params.get('chunk_id')).toBeNull();
    expect(params.get('page')).toBeNull();
  });

  it('keeps the excerpt parameter', () => {
    const url = endpoints.USER.SOURCE_CHUNK('source-1', KEY, 'late pickup');
    const params = new URLSearchParams(url.split('?')[1]);
    expect(params.get('excerpt')).toBe('late pickup');
  });

  it('adds chunk_id and page to disambiguate same-text chunks on two pages', () => {
    const url = endpoints.USER.SOURCE_CHUNK('source-1', KEY, undefined, {
      chunkId: '27',
      page: 5,
    });
    const params = new URLSearchParams(url.split('?')[1]);
    expect(params.get('chunk_key')).toBe(KEY);
    expect(params.get('chunk_id')).toBe('27');
    expect(params.get('page')).toBe('5');
  });

  it('accepts a string page from a saved source record', () => {
    const url = endpoints.USER.SOURCE_CHUNK('source-1', KEY, undefined, {
      page: '12',
    });
    const params = new URLSearchParams(url.split('?')[1]);
    expect(params.get('page')).toBe('12');
    expect(params.get('chunk_id')).toBeNull();
  });

  it('omits empty locator values', () => {
    const url = endpoints.USER.SOURCE_CHUNK('source-1', KEY, undefined, {
      chunkId: '',
      page: '',
    });
    const params = new URLSearchParams(url.split('?')[1]);
    expect(params.get('chunk_id')).toBeNull();
    expect(params.get('page')).toBeNull();
  });
});
