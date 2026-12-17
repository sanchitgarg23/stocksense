"use client";

import type { ReactNode } from "react";

// Labelled form controls with one look. Labels are always visible.

const FIELD =
  "h-10 w-full rounded border border-rule-strong bg-surface px-2.5 text-sm text-ink hover:border-ink-2";

export function Field({ label, htmlFor, children, hint }: { label: string; htmlFor: string; children: ReactNode; hint?: string }) {
  return (
    <div className="flex min-w-0 flex-col gap-1">
      <label htmlFor={htmlFor} className="text-xs font-medium text-ink-2">
        {label}
      </label>
      {children}
      {hint && <span className="text-xs text-ink-2">{hint}</span>}
    </div>
  );
}

export function Select({
  id,
  value,
  onChange,
  options,
  testId,
}: {
  id: string;
  value: string;
  onChange: (v: string) => void;
  options: { value: string; label: string }[];
  testId?: string;
}) {
  return (
    <select id={id} value={value} onChange={(e) => onChange(e.target.value)} className={FIELD} data-testid={testId}>
      {options.map((o) => (
        <option key={o.value} value={o.value}>
          {o.label}
        </option>
      ))}
    </select>
  );
}

export function NumberInput({
  id,
  value,
  onChange,
  min,
  max,
  step = 1,
  testId,
  describedBy,
}: {
  id: string;
  value: string;
  onChange: (v: string) => void;
  min: number;
  max?: number;
  step?: number;
  testId?: string;
  describedBy?: string;
}) {
  return (
    <input
      id={id}
      type="number"
      inputMode="numeric"
      min={min}
      max={max}
      step={step}
      value={value}
      onChange={(e) => onChange(e.target.value)}
      className={`${FIELD} text-right`}
      data-testid={testId}
      aria-describedby={describedBy}
    />
  );
}

export function TextInput({
  id,
  value,
  onChange,
  placeholder,
  testId,
}: {
  id: string;
  value: string;
  onChange: (v: string) => void;
  placeholder?: string;
  testId?: string;
}) {
  return (
    <input
      id={id}
      type="search"
      value={value}
      placeholder={placeholder}
      onChange={(e) => onChange(e.target.value)}
      className={FIELD}
      data-testid={testId}
      autoComplete="off"
      spellCheck={false}
    />
  );
}

export function Button({
  children,
  onClick,
  variant = "secondary",
  testId,
  type = "button",
}: {
  children: ReactNode;
  onClick?: () => void;
  variant?: "primary" | "secondary" | "quiet";
  testId?: string;
  type?: "button" | "submit";
}) {
  const cls =
    variant === "primary"
      ? "bg-primary text-on-primary border-primary hover:opacity-90"
      : variant === "quiet"
        ? "border-transparent text-primary underline underline-offset-4 px-0"
        : "border-rule-strong bg-surface text-ink hover:border-ink-2";
  return (
    <button type={type} onClick={onClick} data-testid={testId} className={`inline-flex h-10 items-center gap-2 rounded border px-3.5 text-sm font-medium ${cls}`}>
      {children}
    </button>
  );
}
