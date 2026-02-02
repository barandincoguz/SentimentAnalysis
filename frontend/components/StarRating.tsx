"use client";

import { Star } from "lucide-react";
import { cn } from "@/lib/utils"; // Shadcn'in birleştirme fonksiyonu (isteğe bağlı ama temizlik için iyi)

interface StarRatingProps {
  rating: number;
  maxRating?: number;
  // size prop'unu kaldırdık, artık CSS ile yönetiyoruz.
}

export default function StarRating({ rating, maxRating = 5 }: StarRatingProps) {
  return (
    <div className="flex gap-1 sm:gap-2">
      {" "}
      {/* Mobilde dar, masaüstünde geniş aralık */}
      {[...Array(maxRating)].map((_, index) => {
        const fillPercentage = Math.max(
          0,
          Math.min(100, (rating - index) * 100),
        );

        // RESPONSIVE BOYUT AYARI:
        // w-8 h-8   -> Mobil (32px)
        // sm:w-10   -> Tablet (40px)
        // lg:w-12   -> Masaüstü (48px)
        const starSizeClass =
          "w-8 h-8 sm:w-10 sm:h-10 lg:w-12 lg:h-12 transition-all duration-300";

        return (
          <div key={index} className="relative inline-block">
            {/* 1. KATMAN: Arka Plan (Boş Çerçeve) */}
            <Star
              className={cn("text-slate-200", starSizeClass)}
              fill="transparent"
              strokeWidth={2} // Çizgiyi biraz kalınlaştırdık, daha net dursun
            />

            {/* 2. KATMAN: Dolgu (Sarı) */}
            <div
              className="absolute top-0 left-0 overflow-hidden h-full"
              style={{ width: `${fillPercentage}%` }}
            >
              <Star
                className={cn("text-yellow-400", starSizeClass)}
                fill="currentColor"
                strokeWidth={0} // İç dolguda kenar çizgisi olmasın
              />
            </div>
          </div>
        );
      })}
    </div>
  );
}
