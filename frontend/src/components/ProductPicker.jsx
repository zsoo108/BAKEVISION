import React, { useEffect, useRef, useState } from 'react';
import { money } from '../services/api';
import fallback from '../assets/product-photos/placeholder.webp';

const photos = import.meta.glob('../assets/product-photos/[0-9]*.webp', { eager: true, query: '?url', import: 'default' });

export function ProductImage({ product, className }) {
  const src = photos['../assets/product-photos/' + product?.class_id + '.webp'] ?? fallback;
  return <img key={src} className={className} src={src} alt=""
    onError={event => {
      if (event.currentTarget.getAttribute('src') !== fallback) event.currentTarget.src = fallback;
    }}/>;
}

export default function ProductPicker({ title, products, single, currentId, available, onDismiss, onApply }) {
  const dialog = useRef(null);
  const search = useRef(null);
  const [query, setQuery] = useState('');
  const [counts, setCounts] = useState(() => new Map());
  const [choice, setChoice] = useState(currentId);

  useEffect(() => {
    const element = dialog.current;
    const opener = document.activeElement;
    element.showModal();
    search.current.focus();
    return () => {
      element.close();
      opener?.focus();
    };
  }, []);

  const term = query.trim().normalize('NFC').toLocaleLowerCase('ko-KR');
  const filtered = products.filter(product => product.name.normalize('NFC').toLocaleLowerCase('ko-KR').includes(term));
  const added = [...counts.values()].reduce((total, count) => total + count, 0);
  const canApply = single ? choice != null && choice !== currentId && available(choice) >= 1 : added > 0;

  return <dialog className="product-picker" ref={dialog} aria-labelledby="product-picker-title"
    onCancel={event => { event.preventDefault(); onDismiss(); }}
    onClick={event => { if (event.target === event.currentTarget) onDismiss(); }}>
    <div className="product-picker-body">
      <header className="product-picker-head">
        <h2 id="product-picker-title">{title}</h2>
        <button type="button" className="text" onClick={onDismiss}>닫기</button>
      </header>
      <input ref={search} type="search" aria-label="상품명 검색" placeholder="상품명 검색"
        value={query} onChange={event => setQuery(event.target.value)}/>
      <div className="product-picker-scroll">
        {!filtered.length && <p className="muted">검색 결과가 없습니다.</p>}
        <div className="product-picker-grid">
          {filtered.map(product => {
            const count = counts.get(product.id) ?? 0;
            return <button type="button" className="product-option" key={product.id}
              aria-pressed={single ? choice === product.id : undefined}
              data-selected={single ? choice === product.id : count > 0}
              disabled={!single ? count >= available(product.id) : product.id !== currentId && available(product.id) < 1}
              onClick={() => {
                if (single) setChoice(product.id);
                else setCounts(previous => new Map(previous).set(product.id,
                  Math.min(available(product.id), (previous.get(product.id) ?? 0) + 1)));
              }}>
              <ProductImage product={product} className="product-option-image"/>
              <strong>{product.name}</strong>
              <span>{money(product.price)}</span>
              {!single && count > 0 && <span className="product-option-count" aria-label={`추가 ${count}개`}>+{count}</span>}
            </button>;
          })}
        </div>
      </div>
      <footer className="product-picker-footer">
        <span className="muted" role="status">{!single && `${added}개 선택`}</span>
        <button type="button" disabled={!canApply}
          onClick={() => onApply(single ? choice : [...counts].map(([product_id, quantity]) => ({ product_id, quantity })))}>
          선택 완료
        </button>
      </footer>
    </div>
  </dialog>;
}
