import type { Metadata } from "next";
import { Geist, Geist_Mono } from "next/font/google";
import { Suspense } from "react";
import { Nav } from "@/components/nav";
import { StatusStrip } from "@/components/status-strip";
import "./globals.css";

const geistSans = Geist({
  variable: "--font-geist-sans",
  subsets: ["latin"],
});

const geistMono = Geist_Mono({
  variable: "--font-geist-mono",
  subsets: ["latin"],
});

export const metadata: Metadata = {
  title: "lazybot",
  description: "Autonomous Yahoo fantasy football manager",
};

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      className={`${geistSans.variable} ${geistMono.variable} h-full antialiased`}
    >
      <body className="flex min-h-full flex-col">
        <header className="sticky top-0 z-10 border-b border-neutral-200 bg-white/90 backdrop-blur dark:border-neutral-800 dark:bg-neutral-950/90">
          <div className="mx-auto flex max-w-5xl flex-wrap items-center gap-x-6 gap-y-2 px-4 py-2.5">
            <span className="font-mono text-sm font-semibold tracking-tight">
              lazybot
            </span>
            <Nav />
            <div className="ml-auto">
              {/* Streams separately: the engine is on Railway and the nav
                  should not wait on a round trip to render. */}
              <Suspense
                fallback={
                  <span className="text-xs text-neutral-400">checking engine…</span>
                }
              >
                <StatusStrip />
              </Suspense>
            </div>
          </div>
        </header>

        <main className="mx-auto w-full max-w-5xl flex-1 px-4 py-6">{children}</main>

        <footer className="mx-auto w-full max-w-5xl px-4 py-6 text-xs text-neutral-500 dark:text-neutral-400">
          Yahoo&rsquo;s Fantasy API is read-only, so every decision here is an
          instruction to act on, never an action already taken.
        </footer>
      </body>
    </html>
  );
}
