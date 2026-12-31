import React, {useEffect, useRef} from 'react';

export default function ReportDialog({title, onClose, children}) {
  const ref = useRef(null);
  useEffect(() => {
    const dialog = ref.current;
    const opener = document.activeElement;
    dialog.showModal();
    return () => {
      dialog.close();
      opener?.focus({preventScroll:true});
    };
  }, []);
  return <dialog className="report-dialog" ref={ref} aria-labelledby="report-dialog-title"
    onCancel={event => { event.preventDefault(); onClose(); }}
    onClick={event => { if (event.target === event.currentTarget) onClose(); }}>
    <div className="report-dialog-body">
      <header>
        <h2 id="report-dialog-title">{title}</h2>
        <button type="button" className="secondary" onClick={onClose} aria-label="닫기">×</button>
      </header>
      {children}
    </div>
  </dialog>;
}
