using System;
using System.Collections.Generic;
using System.Linq;
using System.Windows;
using System.Windows.Controls;
using System.Windows.Media;
using System.Windows.Shapes;

namespace AI3DMeshGen.Controls;

/// <summary>
/// Real-time dual-line GPU graph.
/// Cyan = Core Utilisation %, Purple = VRAM Used %.
/// Keeps the last 60 readings (≈60 seconds at 1 Hz).
/// </summary>
public partial class GPUGraphControl : UserControl
{
    private const int MaxPoints = 60;

    private readonly Queue<double> _coreUtil  = new();
    private readonly Queue<double> _vramUsed  = new();

    private static readonly Color CyanColor   = Color.FromRgb(0x00, 0xCF, 0xFF);
    private static readonly Color PurpleColor = Color.FromRgb(0x8B, 0x5C, 0xF6);
    private static readonly Color GridColor   = Color.FromArgb(0x18, 0xFF, 0xFF, 0xFF);

    public GPUGraphControl()
    {
        InitializeComponent();
    }

    // ── Public API ────────────────────────────────────────────────────────────

    /// <summary>Add a new data point and redraw.</summary>
    public void AddDataPoint(double coreUtilPercent, double vramUsedPercent)
    {
        Enqueue(_coreUtil, coreUtilPercent);
        Enqueue(_vramUsed, vramUsedPercent);
        Draw();
    }

    // ── Drawing ───────────────────────────────────────────────────────────────

    private void Draw()
    {
        GraphCanvas.Children.Clear();

        double w = GraphCanvas.ActualWidth;
        double h = GraphCanvas.ActualHeight;
        if (w <= 0 || h <= 0) return;

        // Subtle horizontal grid at 25 / 50 / 75 / 100 %
        for (int i = 1; i <= 4; i++)
        {
            double y = h * i / 4;
            GraphCanvas.Children.Add(new Line
            {
                X1 = 0, Y1 = y, X2 = w, Y2 = y,
                Stroke          = new SolidColorBrush(GridColor),
                StrokeThickness = 0.5,
            });
        }

        DrawSeries(_coreUtil, CyanColor,   w, h, fillAlpha: 0x18);
        DrawSeries(_vramUsed, PurpleColor, w, h, fillAlpha: 0x10);
    }

    private void DrawSeries(Queue<double> data, Color color, double w, double h, byte fillAlpha)
    {
        if (data.Count < 2) return;

        var pts    = data.ToArray();
        double step = w / (MaxPoints - 1);

        // Filled area under the curve
        var poly = new Polygon { StrokeThickness = 0 };
        poly.Fill = new SolidColorBrush(Color.FromArgb(fillAlpha, color.R, color.G, color.B));
        poly.Points.Add(new Point(0, h));
        for (int i = 0; i < pts.Length; i++)
            poly.Points.Add(new Point(i * step, h - pts[i] / 100.0 * h));
        poly.Points.Add(new Point((pts.Length - 1) * step, h));
        GraphCanvas.Children.Add(poly);

        // Line on top
        var line = new Polyline
        {
            Stroke          = new SolidColorBrush(color),
            StrokeThickness = 1.5,
            StrokeLineJoin  = PenLineJoin.Round,
        };
        for (int i = 0; i < pts.Length; i++)
            line.Points.Add(new Point(i * step, h - pts[i] / 100.0 * h));
        GraphCanvas.Children.Add(line);
    }

    // ── Helpers ───────────────────────────────────────────────────────────────

    private static void Enqueue(Queue<double> q, double value)
    {
        if (q.Count >= MaxPoints) q.Dequeue();
        q.Enqueue(Math.Clamp(value, 0, 100));
    }

    private void GraphCanvas_SizeChanged(object sender, SizeChangedEventArgs e) => Draw();
}
